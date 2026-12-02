"""MedScreen AI — Unified Preventive Health Screening App (ML + DL + Local LM Studio RAG)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DISCLAIMERS,
    DL_CONFIDENCE_THRESHOLD,
    LM_STUDIO_BASE_URL,
    ML_METRICS_PATH,
    RAG_MIN_SIMILARITY,
    WHO_DOCS_DIR,
)
from src.dl_engine import ChestXRayDLEngine
from src.guardrails import validate_health_inputs
from src.ml_engine import DiabetesMLEngine
from src.rag_engine import LMStudioRAGEngine, check_lm_studio_status

st.set_page_config(
    page_title="MedScreen AI — Preventive Health Screening",
    page_icon="🩺",
    layout="wide",
)

UI_TEXT = {
    "ru": {
        "subtitle": "Информационно-профилактический скрининг здоровья: ML (риск диабета) + DL (рентген грудной клетки) + RAG (ВОЗ через LM Studio)",
        "tab_main": "🩺 Скрининг и ИИ-ассистент",
        "tab_models": "📊 Метрики моделей и источники",
        "sidebar_settings": "Настройки системы",
        "lm_section": "Локальный сервер LM Studio",
        "build_index_btn": "Построить / обновить индекс RAG",
        "ml_header": "1. Оценка риска диабета (ML — CDC BRFSS)",
        "dl_header": "2. Анализ рентгена грудной клетки (DL — MobileNetV2)",
        "rag_header": "3. Единый ИИ-ассистент по рекомендациям ВОЗ (RAG + ML + DL)",
        "calc_ml_btn": "Рассчитать риск (ML)",
        "analyze_dl_btn": "Анализировать снимок (DL)",
        "integrated_btn": "Сформировать единый отчёт (ML + DL + ВОЗ)",
        "why_btn": "Почему у меня такой результат?",
        "redflags_btn": "Какие «красные флаги» требуют срочного врача?",
        "kg_btn": "Кант диабетинин алдын алуу (KG)",
        "chat_placeholder": "Задайте вопрос на русском, кыргызском или английском...",
        "ask_btn": "Спросить ассистента",
        "sources_expander": "Показать найденные фрагменты документов ВОЗ",
        "extra_fields": "Дополнительные показатели анкеты (необязательно менять)",
        "input_mode": "Способ ввода ИМТ",
        "mode_hw": "По росту и весу",
        "mode_bmi": "Ввести ИМТ напрямую",
        "integrated_prompt": (
            "Объясни мой результат скрининга: объедини оценку ML-риска диабета (с главными факторами), "
            "результат анализа рентгена (если снимок загружен) и дай конкретные профилактические "
            "рекомендации из документов ВОЗ с указанием источников."
        ),
    },
    "kg": {
        "subtitle": "Маалыматтык-профилактикалык скрининг: ML (диабет тобокелдиги) + DL (көкүрөк рентгени) + RAG (ДСУ / LM Studio)",
        "tab_main": "🩺 Скрининг жана ЖИ-жардамчы",
        "tab_models": "📊 Моделдердин метрикалары жана булактар",
        "sidebar_settings": "Система жөндөөлөрү",
        "lm_section": "Жергиликтүү LM Studio сервери",
        "build_index_btn": "RAG индексин түзүү / жаңыртуу",
        "ml_header": "1. Кант диабетинин тобокелдигин баалоо (ML)",
        "dl_header": "2. Көкүрөк рентгенин талдоо (DL — MobileNetV2)",
        "rag_header": "3. ДСУ сунуштары боюнча бирдиктүү ЖИ-жардамчы (RAG + ML + DL)",
        "calc_ml_btn": "Тобокелдикти эсептөө (ML)",
        "analyze_dl_btn": "Сүрөттү текшерүү (DL)",
        "integrated_btn": "Бирдиктүү отчёт алуу (ML + DL + ДСУ)",
        "why_btn": "Эмне үчүн мындай жыйынтык чыкты?",
        "redflags_btn": "Кайсы кооптуу белгилерде дарыгерге шашылыш кайрылуу керек?",
        "kg_btn": "Кант диабетинин алдын алуу эрежелери",
        "chat_placeholder": "Сурооңузду кыргызча, орусча же англисче жазыңыз...",
        "ask_btn": "Жардамчыдан суроо",
        "sources_expander": "Табылган ДСУ (ВОЗ) документтеринин үзүндүлөрү",
        "extra_fields": "Кошумча көрсөткүчтөр (өзгөртпөй койсо болот)",
        "input_mode": "ИМТ киргизүү ыкмасы",
        "mode_hw": "Бой жана салмак аркылуу",
        "mode_bmi": "ИМТти түз киргизүү",
        "integrated_prompt": (
            "Менин скрининг жыйынтыгымды түшүндүрүп бер: ML кант диабети тобокелдигин (негизги факторлор менен), "
            "рентген жыйынтыгын (эгер жүктөлсө) жана ДСУ (ВОЗ) документтериндеги алдын алуу сунуштарын "
            "булактары менен бириктирип жооп бер."
        ),
    },
    "en": {
        "subtitle": "Preventive Health Screening Assistant: Tabular ML (Diabetes Risk) + DL (Chest X-Ray) + Local RAG (WHO via LM Studio)",
        "tab_main": "🩺 Screening & AI Assistant",
        "tab_models": "📊 Model Metrics & Sources",
        "sidebar_settings": "System Settings",
        "lm_section": "Local LM Studio Server",
        "build_index_btn": "Build / Rebuild RAG Index",
        "ml_header": "1. Diabetes Risk Assessment (ML — CDC BRFSS)",
        "dl_header": "2. Chest X-Ray Screening (DL — MobileNetV2)",
        "rag_header": "3. Unified WHO AI Assistant (RAG + ML + DL)",
        "calc_ml_btn": "Calculate Diabetes Risk (ML)",
        "analyze_dl_btn": "Analyze Chest X-Ray (DL)",
        "integrated_btn": "Generate Integrated Report (ML + DL + WHO)",
        "why_btn": "Why did I get this result?",
        "redflags_btn": "What emergency red flags require urgent care?",
        "kg_btn": "Кант диабетинин алдын алуу (KG)",
        "chat_placeholder": "Ask a health question in English, Russian, or Kyrgyz...",
        "ask_btn": "Ask Assistant",
        "sources_expander": "View retrieved WHO document chunks",
        "extra_fields": "Additional questionnaire fields (optional)",
        "input_mode": "BMI input mode",
        "mode_hw": "Height & Weight",
        "mode_bmi": "Direct BMI value",
        "integrated_prompt": (
            "Explain my screening results in one unified summary: combine my ML diabetes risk and top "
            "input factors, my DL chest X-ray screening output (if provided), and relevant WHO preventive "
            "recommendations with exact document sources."
        ),
    },
}


@st.cache_resource
def load_ml_engine() -> DiabetesMLEngine:
    return DiabetesMLEngine()


@st.cache_resource
def load_dl_engine() -> ChestXRayDLEngine:
    return ChestXRayDLEngine()


def plot_shap_factors(top_factors, lang: str):
    labels = [f"{f.label}\n({f.value:g})" for f in top_factors][::-1]
    values = [f.contribution for f in top_factors][::-1]
    colors = ["#d9534f" if v >= 0 else "#2e8b57" for v in values]

    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    ax.barh(labels, values, color=colors, height=0.58)
    ax.axvline(0, color="#555555", linewidth=0.9)
    xlabel = {
        "en": "SHAP impact on diabetes risk (red = higher risk, green = lower risk)",
        "ru": "Вклад SHAP в риск (красный = выше риск, зелёный = ниже риск)",
        "kg": "SHAP таасири (кызыл = тобокел жогору, жашыл = төмөн)",
    }.get(lang, "SHAP contribution")
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    if "ml_result" not in st.session_state:
        st.session_state.ml_result = None
    if "dl_result" not in st.session_state:
        st.session_state.dl_result = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    ml_engine = load_ml_engine()
    dl_engine = load_dl_engine()

    # Sidebar controls
    with st.sidebar:
        lang_choice = st.selectbox(
            "Language / Язык / Тил",
            options=["ru", "kg", "en"],
            format_func=lambda x: {"ru": "Русский", "kg": "Кыргызча", "en": "English"}[x],
        )
        t = UI_TEXT[lang_choice]
        st.header(t["sidebar_settings"])

        lm_url = st.text_input("LM Studio URL", value=LM_STUDIO_BASE_URL)
        lm_status = check_lm_studio_status(lm_url)

        st.subheader(t["lm_section"])
        if lm_status.connected:
            st.success("LM Studio: Online")
            chat_model = st.selectbox(
                "Chat LLM",
                options=lm_status.models if lm_status.models else [""],
                index=(
                    lm_status.models.index(lm_status.detected_chat_model)
                    if lm_status.detected_chat_model in lm_status.models
                    else 0
                ),
            )
            embed_model = st.selectbox(
                "Embedding Model",
                options=lm_status.models if lm_status.models else [""],
                index=(
                    lm_status.models.index(lm_status.detected_embed_model)
                    if lm_status.detected_embed_model in lm_status.models
                    else 0
                ),
            )
        else:
            st.error("LM Studio: Offline")
            st.caption(
                "Запустите LM Studio → Developer → Start Server (`http://localhost:1234/v1`) "
                "и загрузите LLM + Embedding модель."
            )
            chat_model = ""
            embed_model = ""

        rag_engine = LMStudioRAGEngine(
            base_url=lm_url,
            chat_model=chat_model,
            embed_model=embed_model,
        )

        if st.button(t["build_index_btn"], use_container_width=True, disabled=not lm_status.connected):
            with st.spinner("Indexing WHO documents via LM Studio embeddings..."):
                try:
                    stats = rag_engine.build_index()
                    st.success(
                        f"Indexed {stats['num_documents']} docs ({stats['num_chunks']} chunks) "
                        f"with `{stats['embed_model']}`"
                    )
                except Exception as exc:
                    st.error(str(exc))

        st.divider()
        st.markdown("**Module Status**")
        st.write(f"- ML (LightGBM): {'✅ Ready' if ml_engine.is_ready else '❌ Not trained'}")
        st.write(f"- DL (MobileNetV2 ONNX): {'✅ Ready' if dl_engine.is_ready else '⚠️ Waiting for Colab .onnx'}")
        st.write(f"- RAG Index: {'✅ Ready (' + str(len(rag_engine.chunks)) + ' chunks)' if rag_engine.is_indexed else '⚠️ Not indexed yet'}")

        dl_thresh = st.slider("DL confidence threshold", 0.50, 0.90, DL_CONFIDENCE_THRESHOLD, 0.05)
        rag_min_sim = st.slider("RAG min similarity", 0.30, 0.90, RAG_MIN_SIMILARITY, 0.02)

    # Header + Permanent Medical Disclaimer
    st.title("🩺 MedScreen AI")
    st.caption(t["subtitle"])
    st.warning(DISCLAIMERS[lang_choice])

    tab_main, tab_models = st.tabs([t["tab_main"], t["tab_models"]])

    with tab_main:
        col_ml, col_dl = st.columns([1.25, 1.0], gap="large")

        # ==================== ML COLUMN ====================
        with col_ml:
            st.subheader(t["ml_header"])
            bmi_mode = st.radio(
                t["input_mode"],
                options=["hw", "bmi"],
                format_func=lambda m: t["mode_hw"] if m == "hw" else t["mode_bmi"],
                horizontal=True,
            )

            with st.form("ml_screening_form"):
                c1, c2 = st.columns(2)
                with c1:
                    # Intentionally no hard min_value so invalid values (e.g. age = -5) are handled gracefully by guardrails
                    age_years = st.number_input("Age / Возраст / Жашы (18–120)", value=45.0, step=1.0)
                    if bmi_mode == "hw":
                        height_cm = st.number_input("Height / Рост (cm)", value=170.0, step=1.0)
                        weight_kg = st.number_input("Weight / Вес (kg)", value=75.0, step=0.5)
                        direct_bmi = None
                    else:
                        direct_bmi = st.number_input("BMI / ИМТ (10–80)", value=26.0, step=0.5)
                        height_cm = None
                        weight_kg = None
                    sex = st.selectbox("Sex / Пол / Жынысы", options=[0, 1], format_func=lambda x: "Female / Жен" if x == 0 else "Male / Муж")
                    gen_hlth = st.slider("General Health / Общее здоровье (1=Отлично .. 5=Плохо)", 1, 5, 3)

                with c2:
                    high_bp = st.checkbox("High Blood Pressure / Повышенное давление")
                    high_chol = st.checkbox("High Cholesterol / Повышенный холестерин")
                    phys_act = st.checkbox("Regular Physical Activity / Регулярная активность", value=True)
                    smoker = st.checkbox("Smoker (100+ cigarettes) / Курение")
                    heart_dis = st.checkbox("Heart Disease or Attack / Болезнь сердца")
                    stroke = st.checkbox("History of Stroke / Инсульт в анамнезе")
                    diff_walk = st.checkbox("Difficulty Walking / Трудно ходить по лестнице")
                    fruits = st.checkbox("Daily Fruits / Фрукты каждый день", value=True)
                    veggies = st.checkbox("Daily Vegetables / Овощи каждый день", value=True)

                with st.expander(t["extra_fields"]):
                    e1, e2 = st.columns(2)
                    with e1:
                        phys_hlth = st.number_input("Poor physical health days (0–30)", value=2.0, step=1.0)
                        ment_hlth = st.number_input("Poor mental health days (0–30)", value=2.0, step=1.0)
                        hvy_alc = st.checkbox("Heavy alcohol consumption / Алкоголь")
                    with e2:
                        chol_check = st.checkbox("Cholesterol checked in last 5 yrs", value=True)
                        any_hc = st.checkbox("Has healthcare coverage", value=True)
                        no_doc_cost = st.checkbox("Skipped doctor due to cost")
                        education = st.slider("Education scale (1–6)", 1, 6, 5)
                        income = st.slider("Income scale (1–8)", 1, 8, 5)

                ml_submitted = st.form_submit_button(t["calc_ml_btn"], type="primary", use_container_width=True)

            if ml_submitted:
                raw_inputs = {
                    "age_years": age_years,
                    "bmi": direct_bmi,
                    "height_cm": height_cm,
                    "weight_kg": weight_kg,
                    "HighBP": int(high_bp),
                    "HighChol": int(high_chol),
                    "CholCheck": int(chol_check),
                    "Smoker": int(smoker),
                    "Stroke": int(stroke),
                    "HeartDiseaseorAttack": int(heart_dis),
                    "PhysActivity": int(phys_act),
                    "Fruits": int(fruits),
                    "Veggies": int(veggies),
                    "HvyAlcoholConsump": int(hvy_alc),
                    "AnyHealthcare": int(any_hc),
                    "NoDocbcCost": int(no_doc_cost),
                    "GenHlth": gen_hlth,
                    "MentHlth": ment_hlth,
                    "PhysHlth": phys_hlth,
                    "DiffWalk": int(diff_walk),
                    "Sex": int(sex),
                    "Education": education,
                    "Income": income,
                }
                val_res = validate_health_inputs(raw_inputs, lang=lang_choice)
                if not val_res.is_valid:
                    for err in val_res.errors:
                        st.error(err)
                else:
                    for warn in val_res.warnings:
                        st.warning(warn)
                    if not ml_engine.is_ready:
                        st.error("ML model not found. Run `scripts/train_ml_local.py`.")
                    else:
                        st.session_state.ml_result = ml_engine.predict(
                            val_res.cleaned_features, lang=lang_choice
                        )

            if st.session_state.ml_result is not None:
                res = st.session_state.ml_result
                pct = res.probability * 100
                if res.risk_band == "high":
                    st.error(f"**{res.risk_label}: {pct:.1f}%**")
                elif res.risk_band == "moderate":
                    st.warning(f"**{res.risk_label}: {pct:.1f}%**")
                else:
                    st.success(f"**{res.risk_label}: {pct:.1f}%**")

                st.markdown(res.explanation_text)
                if res.top_factors:
                    st.pyplot(plot_shap_factors(res.top_factors, lang_choice), use_container_width=True)

        # ==================== DL COLUMN ====================
        with col_dl:
            st.subheader(t["dl_header"])
            uploaded = st.file_uploader(
                "Upload Chest X-Ray image (PNG / JPG)",
                accept_multiple_files=False,
            )

            if uploaded is not None:
                img_bytes = uploaded.getvalue()
                try:
                    st.image(img_bytes, caption=uploaded.name, use_container_width=True)
                except Exception:
                    st.info(f"Uploaded file: `{uploaded.name}`")

                if st.button(t["analyze_dl_btn"], type="primary", use_container_width=True):
                    st.session_state.dl_result = dl_engine.predict_bytes(
                        img_bytes,
                        lang=lang_choice,
                        confidence_threshold=dl_thresh,
                    )

            if st.session_state.dl_result is not None:
                dres = st.session_state.dl_result
                if dres.error:
                    st.error(dres.error)
                elif not dres.is_model_ready:
                    st.warning(dres.display_message)
                elif dres.is_low_confidence or not dres.is_likely_xray:
                    st.warning(dres.display_message)
                    for w in dres.warnings:
                        if w != dres.display_message:
                            st.caption(f"⚠️ {w}")
                else:
                    if dres.predicted_class == "Pneumonia":
                        st.error(dres.display_message)
                    else:
                        st.success(dres.display_message)

                    prob_df = pd.DataFrame(
                        {
                            "Class": list(dres.probabilities.keys()),
                            "Probability": [round(v, 3) for v in dres.probabilities.values()],
                        }
                    )
                    st.bar_chart(prob_df.set_index("Class"))

                if dres.diagnostics:
                    with st.expander("Image sanity check diagnostics"):
                        st.json(dres.diagnostics)

        # ==================== UNIFIED RAG SECTION ====================
        st.divider()
        st.subheader(t["rag_header"])

        badges = []
        if st.session_state.ml_result is not None:
            badges.append(f"✅ ML: {st.session_state.ml_result.risk_label} ({st.session_state.ml_result.probability:.0%})")
        else:
            badges.append("⚪ ML: not run yet")
        if st.session_state.dl_result is not None and st.session_state.dl_result.summary_for_rag:
            badges.append(
                f"✅ DL: {st.session_state.dl_result.predicted_class} "
                f"({st.session_state.dl_result.confidence:.0%})"
            )
        else:
            badges.append("⚪ DL: no X-ray analyzed")
        badges.append(f"📚 RAG: {len(rag_engine.chunks)} WHO chunks (LM Studio)")
        st.caption(" | ".join(badges))

        # Quick action buttons (including one-click Integrated Report)
        qb1, qb2, qb3, qb4 = st.columns(4)
        pending_question: str | None = None
        is_integrated_click = False
        if qb1.button(t["integrated_btn"], use_container_width=True, type="primary"):
            has_ml = st.session_state.ml_result is not None
            has_dl = (
                st.session_state.dl_result is not None
                and bool(st.session_state.dl_result.summary_for_rag)
            )
            if not has_ml and not has_dl:
                need_data_msg = {
                    "ru": "Сначала заполните анкету слева и нажмите «Рассчитать риск (ML)» (рентген загружать необязательно), после чего нажмите «Сформировать единый отчёт».",
                    "kg": "Адегенде сол жактагы анкетаны толтуруп «Тобокелдикти эсептөө (ML)» баскычын басыңыз (рентген милдеттүү эмес), андан кийин бирдиктүү отчёт сураңыз.",
                    "en": "Please fill out the questionnaire on the left and click 'Calculate Diabetes Risk (ML)' first (chest X-ray is optional), then click 'Generate Integrated Report'.",
                }
                st.info(need_data_msg.get(lang_choice, need_data_msg["ru"]))
            else:
                pending_question = t["integrated_prompt"]
                is_integrated_click = True
        if qb2.button(t["why_btn"], use_container_width=True):
            pending_question = t["why_btn"]
        if qb3.button(t["redflags_btn"], use_container_width=True):
            pending_question = t["redflags_btn"]
        if qb4.button(t["kg_btn"], use_container_width=True):
            pending_question = "ДСУ боюнча кант диабетинин алдын алуу үчүн эмне кылуу керек?"

        with st.form("rag_chat_form", clear_on_submit=True):
            user_q = st.text_input(
                "Question",
                placeholder=t["chat_placeholder"],
                label_visibility="collapsed",
            )
            ask_clicked = st.form_submit_button(t["ask_btn"], use_container_width=True)
            if ask_clicked and user_q.strip():
                pending_question = user_q.strip()

        if pending_question:
            ml_sum = st.session_state.ml_result.summary_for_rag if st.session_state.ml_result else None
            dl_sum = (
                st.session_state.dl_result.summary_for_rag
                if st.session_state.dl_result and st.session_state.dl_result.summary_for_rag
                else None
            )
            with st.spinner("LM Studio is retrieving WHO guidelines and generating response..."):
                rag_resp = rag_engine.answer(
                    question=pending_question,
                    ml_summary=ml_sum,
                    dl_summary=dl_sum,
                    ui_lang=lang_choice,
                    min_similarity=rag_min_sim,
                    force_integrated=is_integrated_click,
                )
            st.session_state.chat_history.append(
                {
                    "question": pending_question,
                    "response": rag_resp,
                }
            )

        for entry in reversed(st.session_state.chat_history):
            q_text = entry["question"]
            resp = entry["response"]
            with st.chat_message("user"):
                st.markdown(q_text)
            with st.chat_message("assistant"):
                st.markdown(resp.answer)
                meta_parts = [f"status: `{resp.status}`", f"lang: `{resp.language}`"]
                if resp.max_similarity > 0:
                    meta_parts.append(f"top similarity: `{resp.max_similarity:.2f}`")
                if resp.sources:
                    meta_parts.append("sources: " + ", ".join(f"`{s}`" for s in resp.sources))
                st.caption(" · ".join(meta_parts))

                if resp.retrieved_chunks:
                    with st.expander(t["sources_expander"]):
                        for ch in resp.retrieved_chunks:
                            st.markdown(f"**`{ch.source}`** — *{ch.title}* (cosine: `{ch.score:.3f}`)")
                            st.caption(ch.text[:450] + ("..." if len(ch.text) > 450 else ""))

    # ==================== TAB 2: MODEL METRICS & SOURCES ====================
    with tab_models:
        st.subheader("ML Model Comparison (CDC BRFSS 2015 — 253,680 rows, 21 features)")
        if ML_METRICS_PATH.exists():
            metrics = json.loads(ML_METRICS_PATH.read_text(encoding="utf-8"))
            rows = []
            for m_name, m_data in metrics.get("models", {}).items():
                tm = m_data["test"]
                ci = tm.get("roc_auc_95ci", [None, None])
                rows.append(
                    {
                        "Model": m_name,
                        "Train Time (s)": m_data["train_seconds"],
                        "Test ROC-AUC": tm["roc_auc"],
                        "95% CI": f"[{ci[0]}, {ci[1]}]" if ci[0] is not None else "—",
                        "Test PR-AUC": tm["pr_auc"],
                        "Test F1": tm["f1"],
                        "Recall": tm["recall"],
                        "Precision": tm["precision"],
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.subheader("Demographic Slice Analysis (LightGBM Test Set)")
            slice_rows = []
            for s_name, s_data in metrics.get("slice_analysis_lightgbm", {}).items():
                slice_rows.append(
                    {
                        "Slice": s_name,
                        "ROC-AUC": s_data["roc_auc"],
                        "PR-AUC": s_data["pr_auc"],
                        "F1": s_data["f1"],
                        "Recall": s_data["recall"],
                    }
                )
            st.dataframe(pd.DataFrame(slice_rows), use_container_width=True, hide_index=True)
        else:
            st.info("ML metrics not generated yet. Run `scripts/train_ml_local.py`.")

        st.subheader("WHO Knowledge Base Documents (RAG)")
        doc_files = sorted(WHO_DOCS_DIR.glob("*.md"))
        st.write(f"Total documents loaded: **{len(doc_files)}**")
        for p in doc_files:
            first_line = p.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
            st.markdown(f"- `{p.name}` — {first_line}")


if __name__ == "__main__":
    main()
