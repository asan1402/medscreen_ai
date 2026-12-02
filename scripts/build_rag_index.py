"""Build local RAG vector index from data/who_docs using LM Studio /v1/embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_engine import LMStudioRAGEngine, check_lm_studio_status


def main() -> None:
    status = check_lm_studio_status()
    if not status.connected:
        print("[ERROR] LM Studio local server is not running at http://localhost:1234/v1")
        print(f"Details: {status.error}")
        print("\nHow to fix:")
        print("1. Open LM Studio -> Developer tab -> Start Server (port 1234).")
        print("2. Load an embedding model (e.g., nomic-embed-text-v1.5 or bge-m3) and a small LLM (e.g., Qwen3 4B / Gemma 3 4B).")
        print("3. Re-run this script.")
        sys.exit(1)

    print(f"[INFO] Connected to LM Studio at {status.base_url}")
    print(f"[INFO] Loaded models: {status.models}")
    print(f"[INFO] Detected chat model:  {status.detected_chat_model or '(none)'}")
    print(f"[INFO] Detected embed model: {status.detected_embed_model or '(none)'}")

    rag = LMStudioRAGEngine(
        chat_model=status.detected_chat_model,
        embed_model=status.detected_embed_model,
    )
    stats = rag.build_index()
    print("\n[OK] RAG index built successfully via LM Studio!")
    print(f"     Documents indexed : {stats['num_documents']}")
    print(f"     Total chunks      : {stats['num_chunks']}")
    print(f"     Embedding dim     : {stats['embedding_dim']}")
    print(f"     Embedding model   : {stats['embed_model']}")


if __name__ == "__main__":
    main()
