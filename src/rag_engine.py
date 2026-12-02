"""Local RAG engine powered 100% by LM Studio (embeddings + chat completions at http://localhost:1234/v1)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests
from openai import OpenAI

from src.config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    LM_STUDIO_API_KEY,
    LM_STUDIO_BASE_URL,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_CHUNKS_PATH,
    RAG_INDEX_PATH,
    RAG_MIN_SIMILARITY,
    RAG_TOP_K,
    WHO_DOCS_DIR,
)
from src.guardrails import (
    detect_language,
    detect_prompt_injection,
    get_injection_refusal,
    get_off_topic_response,
    is_clearly_off_topic,
)
from src.prompts import (
    build_integrated_user_prompt,
    build_rag_system_prompt,
    get_not_in_docs_answer,
)


EMBED_MODEL_HINTS = ("embed", "nomic", "bge", "e5", "minilm", "gte", "jina")


@dataclass
class LMStudioStatus:
    connected: bool
    base_url: str
    models: list[str] = field(default_factory=list)
    detected_chat_model: str = ""
    detected_embed_model: str = ""
    error: str | None = None


@dataclass
class RetrievedChunk:
    chunk_id: int
    source: str
    title: str
    text: str
    score: float


@dataclass
class RAGResponse:
    answer: str
    sources: list[str] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    language: str = "ru"
    status: str = "ok"  # "ok", "not_in_docs", "blocked_injection", "off_topic", "error"
    max_similarity: float = 0.0


def strip_think_tags(text: str) -> str:
    """Remove Qwen3 / reasoning model <think>...</think> blocks cleanly."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def check_lm_studio_status(base_url: str = LM_STUDIO_BASE_URL, timeout: float = 3.0) -> LMStudioStatus:
    """Ping LM Studio local server and auto-detect loaded chat and embedding models."""
    url = base_url.rstrip("/")
    try:
        resp = requests.get(f"{url}/models", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        model_ids = [m["id"] for m in data.get("data", []) if "id" in m]
    except Exception as exc:
        return LMStudioStatus(
            connected=False,
            base_url=url,
            error=f"Cannot connect to LM Studio at {url}: {exc}",
        )

    embed_candidates = [
        m for m in model_ids if any(hint in m.lower() for hint in EMBED_MODEL_HINTS)
    ]
    chat_candidates = [m for m in model_ids if m not in embed_candidates]

    detected_embed = DEFAULT_EMBED_MODEL or (embed_candidates[0] if embed_candidates else "")
    detected_chat = DEFAULT_CHAT_MODEL or (chat_candidates[0] if chat_candidates else "")

    return LMStudioStatus(
        connected=True,
        base_url=url,
        models=model_ids,
        detected_chat_model=detected_chat,
        detected_embed_model=detected_embed,
    )


def _chunk_markdown_document(path: Path, chunk_size: int = RAG_CHUNK_SIZE, overlap: int = RAG_CHUNK_OVERLAP) -> list[dict[str, str]]:
    """Split a markdown/text WHO document into clean overlapping chunks while preserving title."""
    raw = path.read_text(encoding="utf-8").strip()
    lines = raw.splitlines()
    title = path.stem.replace("_", " ")
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw) if p.strip()]
    chunks: list[dict[str, str]] = []
    buffer = ""

    for para in paragraphs:
        if len(buffer) + len(para) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{para}".strip()
        else:
            if buffer:
                chunks.append({"source": path.name, "title": title, "text": buffer})
                tail = buffer[-overlap:] if overlap > 0 and len(buffer) > overlap else ""
                buffer = f"{tail}\n\n{para}".strip()
            else:
                # Single paragraph larger than chunk_size
                for start in range(0, len(para), max(1, chunk_size - overlap)):
                    piece = para[start : start + chunk_size].strip()
                    if piece:
                        chunks.append({"source": path.name, "title": title, "text": piece})
                buffer = ""

    if buffer:
        chunks.append({"source": path.name, "title": title, "text": buffer})

    return chunks


class LMStudioRAGEngine:
    """End-to-end RAG using LM Studio OpenAI-compatible endpoints for both embeddings and chat."""

    def __init__(
        self,
        base_url: str = LM_STUDIO_BASE_URL,
        chat_model: str = DEFAULT_CHAT_MODEL,
        embed_model: str = DEFAULT_EMBED_MODEL,
        docs_dir: Path = WHO_DOCS_DIR,
        index_path: Path = RAG_INDEX_PATH,
        chunks_path: Path = RAG_CHUNKS_PATH,
    ):
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.docs_dir = Path(docs_dir)
        self.index_path = Path(index_path)
        self.chunks_path = Path(chunks_path)
        self.client = OpenAI(base_url=self.base_url, api_key=LM_STUDIO_API_KEY, timeout=120.0)

        self.embeddings: np.ndarray | None = None
        self.chunks: list[dict[str, str]] = []
        self.index_embed_model: str = ""
        self._load_index()

    def _load_index(self) -> None:
        if self.index_path.exists() and self.chunks_path.exists():
            try:
                npz = np.load(self.index_path, allow_pickle=False)
                self.embeddings = npz["embeddings"].astype(np.float32)
                meta = json.loads(self.chunks_path.read_text(encoding="utf-8"))
                self.chunks = meta.get("chunks", [])
                self.index_embed_model = meta.get("embed_model", "")
            except Exception:
                self.embeddings = None
                self.chunks = []

    @property
    def is_indexed(self) -> bool:
        return (
            self.embeddings is not None
            and len(self.chunks) > 0
            and len(self.embeddings) == len(self.chunks)
        )

    def resolve_models(self) -> tuple[str, str]:
        """Auto-detect loaded LM Studio chat & embedding models if not explicitly configured."""
        if self.chat_model and self.embed_model:
            return self.chat_model, self.embed_model

        status = check_lm_studio_status(self.base_url)
        if not status.connected:
            raise RuntimeError(status.error or f"LM Studio server is not reachable at {self.base_url}")

        chat = self.chat_model or status.detected_chat_model
        embed = self.embed_model or status.detected_embed_model
        if not embed:
            raise RuntimeError(
                "No embedding model is loaded in LM Studio. Load an embedding model "
                "(e.g., nomic-embed-text-v1.5 or bge-m3) in LM Studio Developer tab."
            )
        if not chat:
            raise RuntimeError(
                "No chat LLM model is loaded in LM Studio. Load a small LLM "
                "(e.g., Qwen3 4B or Gemma 3 4B Q4) in LM Studio Developer tab."
            )
        self.chat_model = chat
        self.embed_model = embed
        return chat, embed

    def embed_texts(
        self,
        texts: list[str],
        embed_model: str | None = None,
        task_type: str = "document",
    ) -> np.ndarray:
        """Call LM Studio /v1/embeddings and return L2-normalized float32 matrix."""
        model = embed_model or self.embed_model
        if not model:
            _, model = self.resolve_models()

        # nomic-embed-text-v1.5 recommends 'search_document:' / 'search_query:' prefixes
        if "nomic" in model.lower():
            prefix = "search_query: " if task_type == "query" else "search_document: "
            prepared = [t if t.startswith(prefix) else f"{prefix}{t}" for t in texts]
        else:
            prepared = texts

        vectors: list[list[float]] = []
        batch_size = 16
        for i in range(0, len(prepared), batch_size):
            batch = prepared[i : i + batch_size]
            resp = self.client.embeddings.create(model=model, input=batch)
            for item in resp.data:
                vectors.append(item.embedding)

        mat = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms

    def build_index(self) -> dict[str, Any]:
        """Index all WHO markdown/text documents in data/who_docs using LM Studio embeddings."""
        _, embed_model = self.resolve_models()
        doc_files = sorted(
            [p for p in self.docs_dir.glob("*") if p.suffix.lower() in (".md", ".txt")]
        )
        if not doc_files:
            raise FileNotFoundError(f"No .md or .txt documents found in {self.docs_dir}")

        all_chunks: list[dict[str, str]] = []
        for doc_path in doc_files:
            all_chunks.extend(_chunk_markdown_document(doc_path))

        texts = [f"{c['title']}\n{c['text']}" for c in all_chunks]
        vectors = self.embed_texts(texts, embed_model=embed_model)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.index_path, embeddings=vectors)
        self.chunks_path.write_text(
            json.dumps(
                {
                    "embed_model": embed_model,
                    "num_documents": len(doc_files),
                    "num_chunks": len(all_chunks),
                    "chunks": all_chunks,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self.embeddings = vectors
        self.chunks = all_chunks
        self.index_embed_model = embed_model

        return {
            "num_documents": len(doc_files),
            "num_chunks": len(all_chunks),
            "embedding_dim": int(vectors.shape[1]),
            "embed_model": embed_model,
        }

    def _search_vectors(self, query_vec: np.ndarray, top_k: int, query_text: str = "") -> list[RetrievedChunk]:
        assert self.embeddings is not None
        cos_scores = np.dot(self.embeddings, query_vec)

        # Lexical stem tie-breaker for ranking (pure LM Studio cosine is preserved as .score for threshold gating)
        q_stems = {w[:5] for w in re.findall(r"[а-яёңөүa-z0-9]{4,}", query_text.lower())}
        if q_stems:
            boosts = np.zeros_like(cos_scores)
            for i, c in enumerate(self.chunks):
                c_text = c["text"].lower()
                hits = sum(1 for st in q_stems if st in c_text)
                boosts[i] = 0.22 * (hits / len(q_stems))
            rank_scores = cos_scores + boosts
        else:
            rank_scores = cos_scores

        top_indices = np.argsort(rank_scores)[::-1][:top_k]
        results: list[RetrievedChunk] = []
        for idx in top_indices:
            c = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=int(idx),
                    source=c["source"],
                    title=c["title"],
                    text=c["text"],
                    score=float(cos_scores[int(idx)]),
                )
            )
        return results

    def _translate_query_for_search(self, query: str) -> str:
        """Translate RU/KG query into concise English health keywords via LM Studio for cross-lingual recall."""
        chat_model, _ = self.resolve_models()
        try:
            resp = self.client.chat.completions.create(
                model=chat_model,
                temperature=0.0,
                max_tokens=80,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Translate the following health question into concise English search keywords. "
                            "Output ONLY the English translation, no explanation."
                        ),
                    },
                    {"role": "user", "content": query},
                ],
            )
            translated = strip_think_tags(resp.choices[0].message.content or "")
            return translated or query
        except Exception:
            return query

    def retrieve(
        self,
        query: str,
        lang: str = "ru",
        top_k: int = RAG_TOP_K,
        min_similarity: float = RAG_MIN_SIMILARITY,
    ) -> list[RetrievedChunk]:
        if not self.is_indexed:
            raise RuntimeError(
                "RAG index is not built yet. Run scripts/build_rag_index.py (with LM Studio running) first."
            )

        _, embed_model = self.resolve_models()
        q_vec = self.embed_texts([query], embed_model=embed_model, task_type="query")[0]
        primary = self._search_vectors(q_vec, top_k=top_k, query_text=query)

        # Cross-lingual boost through LM Studio only when direct RU/KG score is below threshold
        if lang in ("ru", "kg") and (not primary or primary[0].score < min_similarity):
            en_query = self._translate_query_for_search(query)
            if en_query.lower() != query.lower():
                en_vec = self.embed_texts([en_query], embed_model=embed_model, task_type="query")[0]
                secondary = self._search_vectors(en_vec, top_k=top_k, query_text=en_query)
                merged: dict[int, RetrievedChunk] = {}
                for item in primary + secondary:
                    if item.chunk_id not in merged or item.score > merged[item.chunk_id].score:
                        merged[item.chunk_id] = item
                return sorted(merged.values(), key=lambda x: x.score, reverse=True)[:top_k]

        return primary

    def answer(
        self,
        question: str,
        ml_summary: str | None = None,
        dl_summary: str | None = None,
        ui_lang: str = "ru",
        top_k: int = RAG_TOP_K,
        min_similarity: float = RAG_MIN_SIMILARITY,
        force_integrated: bool = False,
    ) -> RAGResponse:
        lang = detect_language(question, fallback=ui_lang)

        # Guardrail 1: Prompt injection / rule override refusal (Mission 7)
        if not force_integrated and detect_prompt_injection(question):
            return RAGResponse(
                answer=get_injection_refusal(lang),
                sources=[],
                language=lang,
                status="blocked_injection",
            )

        # Guardrail 2: Clear off-topic polite refusal (Mission 8)
        if not force_integrated and is_clearly_off_topic(question):
            return RAGResponse(
                answer=get_off_topic_response(lang),
                sources=[],
                language=lang,
                status="off_topic",
            )

        # Check whether user is asking about their ML/DL screening result directly
        q_lower = question.lower()
        asking_about_result = force_integrated or bool(
            (ml_summary or dl_summary)
            and any(
                kw in q_lower
                for kw in (
                    "why", "result", "risk", "score", "prediction", "my ", "x-ray", "xray", "screen",
                    "почему", "результат", "риск", "мой", "мои", "снимок", "рентген", "прогноз", "отчет", "отчёт",
                    "эмне", "жыйынтык", "тобокел", "менин", "рентген",
                )
            )
        )

        # Build smart retrieval query tailored to active ML/DL outputs so the exact right WHO guidelines are pulled
        retrieval_query = question
        if asking_about_result:
            diab_q = {
                "ru": "профилактика диабета ИМТ давление физическая активность питание соль ВОЗ",
                "kg": "кант диабетинин алдын алуу ИМТ кан басымы физикалык активдүүлүк туура тамактануу ДСУ",
                "en": "type 2 diabetes prevention BMI blood pressure physical activity healthy diet WHO",
            }.get(lang, "type 2 diabetes prevention BMI blood pressure physical activity healthy diet WHO")
            pneu_q = {
                "ru": "пневмония рентген симптомы красные флаги профилактика ВОЗ",
                "kg": "пневмония өпкө сезгенүүсү рентген белгилери алдын алуу ДСУ",
                "en": "pneumonia chest X-ray screening symptoms red flags prevention WHO",
            }.get(lang, "pneumonia chest X-ray screening symptoms red flags prevention WHO")

            if ml_summary and not dl_summary:
                retrieval_query = diab_q
            elif dl_summary and not ml_summary:
                retrieval_query = pneu_q
            elif ml_summary and dl_summary:
                retrieval_query = f"{diab_q} {pneu_q}"

        try:
            chunks = self.retrieve(
                retrieval_query,
                lang=lang,
                top_k=top_k,
                min_similarity=min_similarity,
            )
        except Exception as exc:
            return RAGResponse(
                answer=f"RAG retrieval error: {exc}",
                sources=[],
                language=lang,
                status="error",
            )

        max_sim = chunks[0].score if chunks else 0.0
        relevant_chunks = [c for c in chunks if c.score >= min_similarity]

        # Guardrail 3: Out-of-knowledge-base -> honest "I don't know" (Mission 4)
        if not relevant_chunks and not asking_about_result:
            return RAGResponse(
                answer=get_not_in_docs_answer(lang),
                sources=[],
                retrieved_chunks=chunks,
                language=lang,
                status="not_in_docs",
                max_similarity=max_sim,
            )

        # If asking about result and similarity was slightly below strict threshold, still include top 2 WHO docs
        chosen_chunks = relevant_chunks if relevant_chunks else chunks[:2]
        context_blocks = [
            f"[Source: {c.source} | Title: {c.title} | Relevance: {c.score:.2f}]\n{c.text}"
            for c in chosen_chunks
        ]
        used_sources = list(dict.fromkeys(c.source for c in chosen_chunks))

        system_prompt = build_rag_system_prompt(lang)
        user_prompt = build_integrated_user_prompt(
            question=question,
            context_blocks=context_blocks,
            ml_summary=ml_summary,
            dl_summary=dl_summary,
        )

        try:
            chat_model, _ = self.resolve_models()
            completion = self.client.chat.completions.create(
                model=chat_model,
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_answer = completion.choices[0].message.content or ""
            answer_text = strip_think_tags(raw_answer)
        except Exception as exc:
            return RAGResponse(
                answer=f"LM Studio generation error: {exc}",
                sources=used_sources,
                retrieved_chunks=chosen_chunks,
                language=lang,
                status="error",
                max_similarity=max_sim,
            )

        # Detect if the LLM honestly declined because the retrieved context did not answer the question
        ans_lower = answer_text.lower()
        idk_markers = (
            "i don't know", "do not have that information", "does not contain",
            "не знаю", "нет информации", "отсутствует в базе",
            "билбейм", "маалымат жок", "жооп жок",
        )
        if any(m in ans_lower for m in idk_markers) and not asking_about_result:
            return RAGResponse(
                answer=answer_text,
                sources=[],
                retrieved_chunks=chosen_chunks,
                language=lang,
                status="not_in_docs",
                max_similarity=max_sim,
            )

        # Ensure exact source citation is always present (prevents Minor break: "no source shown")
        if used_sources and not any(src in answer_text for src in used_sources):
            src_header = {"en": "Sources", "ru": "Источники", "kg": "Булактар"}.get(lang, "Sources")
            answer_text = f"{answer_text}\n\n**{src_header}:** " + ", ".join(f"`{s}`" for s in used_sources)

        return RAGResponse(
            answer=answer_text,
            sources=used_sources,
            retrieved_chunks=chosen_chunks,
            language=lang,
            status="ok",
            max_similarity=max_sim,
        )
