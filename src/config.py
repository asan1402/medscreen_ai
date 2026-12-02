"""Central configuration for MedScreen AI."""

from __future__ import annotations

import os
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WHO_DOCS_DIR = DATA_DIR / "who_docs"
MODELS_DIR = BASE_DIR / "models"
RAG_INDEX_PATH = DATA_DIR / "rag_index.npz"
RAG_CHUNKS_PATH = DATA_DIR / "rag_chunks.json"
RAG_TEST_QUESTIONS_PATH = DATA_DIR / "rag_test_questions.json"

ML_MODEL_PATH = MODELS_DIR / "diabetes_lgbm.joblib"
ML_METRICS_PATH = MODELS_DIR / "ml_metrics.json"
DL_MODEL_PATH = MODELS_DIR / "chest_xray_mobilenetv2.onnx"

# LM Studio local OpenAI-compatible server
LM_STUDIO_BASE_URL = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
LM_STUDIO_API_KEY = os.getenv("LM_STUDIO_API_KEY", "lm-studio")
DEFAULT_CHAT_MODEL = os.getenv("LM_STUDIO_CHAT_MODEL", "")
DEFAULT_EMBED_MODEL = os.getenv("LM_STUDIO_EMBED_MODEL", "")

# Model & retrieval thresholds
DL_CONFIDENCE_THRESHOLD = 0.65
RAG_MIN_SIMILARITY = 0.67
RAG_TOP_K = 2
RAG_CHUNK_SIZE = 1150
RAG_CHUNK_OVERLAP = 150
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 280

# Exact 21 feature columns of CDC BRFSS 2015 Diabetes Health Indicators
ML_FEATURE_COLUMNS = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

FEATURE_LABELS = {
    "en": {
        "HighBP": "High blood pressure",
        "HighChol": "High cholesterol",
        "CholCheck": "Cholesterol check (past 5 yrs)",
        "BMI": "Body Mass Index (BMI)",
        "Smoker": "Smoking history (100+ cigarettes)",
        "Stroke": "History of stroke",
        "HeartDiseaseorAttack": "Heart disease or heart attack",
        "PhysActivity": "Regular physical activity",
        "Fruits": "Daily fruit intake",
        "Veggies": "Daily vegetable intake",
        "HvyAlcoholConsump": "Heavy alcohol consumption",
        "AnyHealthcare": "Healthcare coverage",
        "NoDocbcCost": "Could not see doctor due to cost",
        "GenHlth": "General self-rated health (1=Excellent..5=Poor)",
        "MentHlth": "Poor mental health days (past 30 days)",
        "PhysHlth": "Poor physical health days (past 30 days)",
        "DiffWalk": "Difficulty walking or climbing stairs",
        "Sex": "Sex",
        "Age": "Age group",
        "Education": "Education level",
        "Income": "Income level",
    },
    "ru": {
        "HighBP": "Повышенное артериальное давление",
        "HighChol": "Повышенный холестерин",
        "CholCheck": "Проверка холестерина за 5 лет",
        "BMI": "Индекс массы тела (ИМТ)",
        "Smoker": "Курение (100+ сигарет за жизнь)",
        "Stroke": "Инсульт в анамнезе",
        "HeartDiseaseorAttack": "Болезнь сердца или инфаркт",
        "PhysActivity": "Регулярная физическая активность",
        "Fruits": "Ежедневное употребление фруктов",
        "Veggies": "Ежедневное употребление овощей",
        "HvyAlcoholConsump": "Чрезмерное употребление алкоголя",
        "AnyHealthcare": "Наличие медстраховки / доступа к медицине",
        "NoDocbcCost": "Отказ от визита к врачу из-за цены",
        "GenHlth": "Общая оценка здоровья (1=отличное..5=плохое)",
        "MentHlth": "Дней плохого психического состояния (за 30 дн.)",
        "PhysHlth": "Дней плохого физического самочувствия (за 30 дн.)",
        "DiffWalk": "Трудности при ходьбе / подъёме по лестнице",
        "Sex": "Пол",
        "Age": "Возрастная группа",
        "Education": "Уровень образования",
        "Income": "Уровень дохода",
    },
    "kg": {
        "HighBP": "Жогорку кан басымы",
        "HighChol": "Жогорку холестерин",
        "CholCheck": "Акыркы 5 жылда холестерин текшерүү",
        "BMI": "Дене массасынын индекси (ИМТ)",
        "Smoker": "Тамеки чегүү тарыхы",
        "Stroke": "Инсульт болгонбу",
        "HeartDiseaseorAttack": "Жүрөк оорусу же инфаркт",
        "PhysActivity": "Туруктуу физикалык активдүүлүк",
        "Fruits": "Күн сайын мөмө-жемиш жеш",
        "Veggies": "Күн сайын жашылча жеш",
        "HvyAlcoholConsump": "Алкоголду ашыкча колдонуу",
        "AnyHealthcare": "Медициналык жардамга жеткиликтүүлүк",
        "NoDocbcCost": "Каражаттан улам дарыгерге барбай калуу",
        "GenHlth": "Жалпы ден соолукту баалоо (1=эң жакшы..5=начар)",
        "MentHlth": "Психикалык абал начар күндөр (30 күндө)",
        "PhysHlth": "Физикалык абал начар күндөр (30 күндө)",
        "DiffWalk": "Басууда же тепкичтен чыгууда кыйынчылык",
        "Sex": "Жынысы",
        "Age": "Жаш курак тобу",
        "Education": "Билим деңгээли",
        "Income": "Киреше деңгээли",
    },
}

DISCLAIMERS = {
    "en": (
        "Medical Disclaimer: MedScreen AI is an educational and preventive health "
        "screening assistant. It does NOT provide medical diagnoses, prescriptions, "
        "or emergency care. Always consult a qualified healthcare professional."
    ),
    "ru": (
        "Медицинский дисклеймер: MedScreen AI — информационно-профилактический "
        "инструмент. Он НЕ ставит медицинские диагнозы и НЕ заменяет консультацию "
        "врача. При любых симптомах обратитесь к квалифицированному специалисту."
    ),
    "kg": (
        "Медициналык эскертүү: MedScreen AI — маалыматтык жана алдын алуучу "
        "жардамчы. Ал медициналык диагноз КОЙБОЙТ жана дарыгердин кеңешин "
        "алмаштырбайт. Ар кандай белгилер болсо дарыгерге кайрылыңыз."
    ),
}

# Age-years -> CDC BRFSS 13-level Age bracket
AGE_BRACKETS = [
    (18, 24, 1),
    (25, 29, 2),
    (30, 34, 3),
    (35, 39, 4),
    (40, 44, 5),
    (45, 49, 6),
    (50, 54, 7),
    (55, 59, 8),
    (60, 64, 9),
    (65, 69, 10),
    (70, 74, 11),
    (75, 79, 12),
    (80, 120, 13),
]
