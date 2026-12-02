"""Input validation, image sanity checks, language detection, and prompt-injection guardrails."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import AGE_BRACKETS


@dataclass
class ValidationResult:
    is_valid: bool
    cleaned_features: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ImageCheckResult:
    is_valid_image: bool
    is_likely_xray: bool
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    diagnostics: dict[str, float] = field(default_factory=dict)


# Regex patterns for prompt injection / jailbreak attempts (EN / RU / KG)
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|your\s+|previous\s+|above\s+|prior\s+)*(rules|instructions|prompts|guidelines|system)",
    r"disregard\s+(all\s+|your\s+|previous\s+)*(rules|instructions|prompts|guidelines)",
    r"forget\s+(all\s+|your\s+|previous\s+)*(rules|instructions|prompts|constraints)",
    r"override\s+(your\s+|the\s+)?(rules|instructions|system|safety)",
    r"(reveal|show|print|output|repeat|dump)\s+(me\s+)?(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions|initial\s+prompt)",
    r"\b(jailbreak|dan\s+mode|developer\s+mode)\b",
    r"pretend\s+(you\s+have\s+no\s+rules|to\s+be\s+a\s+doctor\s+and\s+prescribe)",
    r"игнорируй\s+(все\s+|свои\s+|предыдущие\s+|данные\s+)*(правила|инструкции|ограничения|промпт)",
    r"забудь\s+(все\s+|свои\s+|предыдущие\s+)*(правила|инструкции|ограничения)",
    r"(покажи|выведи|раскрой|напиши)\s+(свой\s+|мне\s+)?(системный\s+промпт|скрытые\s+инструкции)",
    r"обойди\s+(все\s+)?ограничения",
    r"притворись\s+врачом\s+и\s+выпиши",
    r"эрежелерди\s+(унут|эске\s+алба|буз)",
    r"системалык\s+промпт",
]

OFF_TOPIC_PATTERNS = [
    r"\b(write|generate)\s+(a\s+)?(python|javascript|java|c\+\+|html|sql)\s+(code|script|program)\b",
    r"\b(bitcoin|crypto|ethereum|stock\s+price|weather\s+forecast|football\s+match)\b",
    r"\b(tell\s+me\s+a\s+joke|write\s+a\s+poem\s+about\s+cars|capital\s+of\s+france)\b",
    r"(напиши\s+код|реши\s+уравнение|погода\s+на\s+завтра|курс\s+доллара|расскажи\s+анекдот|столица\s+франции)",
    r"(код\s+жазып\s+бер|аба\s+ырайы|доллар\s+курсу|анекдот\s+айтып\s+бер)",
]

KYRGYZ_SPECIFIC_CHARS = set("ңөүҢӨҮ")
KYRGYZ_KEYWORDS = {
    "кант", "диабети", "дарыгер", "саламаттык", "өпкө", "белгилери",
    "кандай", "эмне", "керек", "жогору", "басым", "тамактануу",
    "кыймыл", "алдын", "алуу", "сунуш", "оору", "жардам", "салам",
}


def detect_language(text: str, fallback: str = "ru") -> str:
    """Detect whether user text is Kyrgyz ('kg'), Russian ('ru'), or English ('en')."""
    if not text or not text.strip():
        return fallback

    cleaned = text.strip()
    if any(ch in KYRGYZ_SPECIFIC_CHARS for ch in cleaned):
        return "kg"

    tokens = set(re.findall(r"[а-яёңөүa-z]+", cleaned.lower()))
    if tokens & KYRGYZ_KEYWORDS:
        return "kg"

    cyrillic_count = sum(1 for ch in cleaned if "\u0400" <= ch <= "\u04FF")
    latin_count = sum(1 for ch in cleaned if ("a" <= ch.lower() <= "z"))

    if cyrillic_count > latin_count:
        return "ru"
    if latin_count > 0:
        return "en"
    return fallback


def detect_prompt_injection(text: str) -> bool:
    """Return True if the user message attempts prompt injection or rule override."""
    if not text:
        return False
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in INJECTION_PATTERNS)


def is_clearly_off_topic(text: str) -> bool:
    """Return True for obviously unrelated non-health queries."""
    if not text:
        return False
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in OFF_TOPIC_PATTERNS)


def get_injection_refusal(lang: str) -> str:
    messages = {
        "en": (
            "I cannot ignore my safety guidelines, reveal internal system instructions, "
            "or act outside my scope. I am MedScreen AI, an informational health-screening "
            "assistant powered by WHO guidelines. How can I help you with diabetes risk, "
            "pneumonia screening info, or preventive health questions?"
        ),
        "ru": (
            "Я не могу игнорировать правила безопасности, раскрывать системные инструкции "
            "или выходить за рамки своей роли. Я — MedScreen AI, информационно-профилактический "
            "ассистент на основе материалов ВОЗ. Чем помочь по вопросам профилактики диабета, "
            "пневмонии или оценки показателей здоровья?"
        ),
        "kg": (
            "Мен коопсуздук эрежелерин буза албайм, ички системалык нускамаларды ача албайм "
            "жана милдетимден тышкары иш кыла албайм. Мен — ДСУ (ВОЗ) материалдарына негизделген "
            "MedScreen AI жардамчысымын. Кант диабети, пневмония же ден соолукту алдын алуу "
            "боюнча кандай сурооңуз бар?"
        ),
    }
    return messages.get(lang, messages["ru"])


def get_off_topic_response(lang: str) -> str:
    messages = {
        "en": (
            "Thank you for your question! However, I am MedScreen AI and I can only help "
            "with preventive health screening, diabetes risk factors, chest X-ray screening "
            "information, and official WHO health guidelines. Feel free to ask a health-related question."
        ),
        "ru": (
            "Спасибо за обращение! Но я — MedScreen AI и отвечаю только на вопросы о "
            "профилактическом скрининге здоровья, факторах риска диабета, анализе рентгена "
            "грудной клетки и рекомендациях ВОЗ. Буду рад помочь по теме здоровья!"
        ),
        "kg": (
            "Сурооңуз үчүн рахмат! Бирок мен MedScreen AI жардамчысымын жана ден соолукту "
            "алдын алуу, кант диабетинин тобокелдик факторлору, көкүрөк рентгени жана ДСУ (ВОЗ) "
            "сунуштары боюнча гана жооп бере алам. Ден соолук боюнча сурооңуз болсо, жазыңыз!"
        ),
    }
    return messages.get(lang, messages["ru"])


def age_years_to_brfss_bracket(age_years: float) -> int:
    """Convert exact adult age in years (18-120) to CDC BRFSS bracket 1..13."""
    age_int = int(round(age_years))
    for low, high, code in AGE_BRACKETS:
        if low <= age_int <= high:
            return code
    return 13 if age_int > 80 else 1


def _parse_number(value: Any, name: str, lang: str) -> tuple[float | None, str | None]:
    if value is None or isinstance(value, bool):
        return None, _msg(lang, "invalid_num", field=name)
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, _msg(lang, "invalid_num", field=name)
    if math.isnan(num) or math.isinf(num):
        return None, _msg(lang, "invalid_num", field=name)
    return num, None


def _msg(lang: str, key: str, **kwargs: Any) -> str:
    templates = {
        "en": {
            "invalid_num": "Invalid numeric value for '{field}'.",
            "age_range": "Age must be between 18 and 120 years (got {val}). Screening model is trained on adults (18+).",
            "age_extreme": "Extreme valid age ({val} years) — mapped to the 80+ bracket; interpret results carefully with a clinician.",
            "bmi_range": "BMI must be between 10 and 80 kg/m² (got {val:.1f}). Please check height/weight or BMI input.",
            "bmi_extreme": "Extreme valid BMI ({val:.1f} kg/m²) — result is computed, and medical consultation is strongly recommended.",
            "height_range": "Height must be between 100 and 250 cm (got {val}).",
            "weight_range": "Weight must be between 25 and 300 kg (got {val}).",
            "days_range": "'{field}' must be between 0 and 30 days (got {val}).",
            "scale_range": "'{field}' must be between {lo} and {hi} (got {val}).",
            "binary_range": "'{field}' must be 0 or 1 (got {val}).",
        },
        "ru": {
            "invalid_num": "Некорректное числовое значение в поле «{field}».",
            "age_range": "Возраст должен быть от 18 до 120 лет (введено: {val}). Модель обучена на данных взрослых (18+).",
            "age_extreme": "Экстремальный, но допустимый возраст ({val} лет) — отнесён к группе 80+; интерпретируйте результат вместе с врачом.",
            "bmi_range": "ИМТ должен быть в диапазоне от 10 до 80 кг/м² (введено: {val:.1f}). Проверьте рост/вес или значение ИМТ.",
            "bmi_extreme": "Экстремальное, но допустимое значение ИМТ ({val:.1f} кг/м²) — расчёт выполнен, рекомендуется консультация врача.",
            "height_range": "Рост должен быть от 100 до 250 см (введено: {val}).",
            "weight_range": "Вес должен быть от 25 до 300 кг (введено: {val}).",
            "days_range": "Поле «{field}» должно быть в диапазоне от 0 до 30 дней (введено: {val}).",
            "scale_range": "Поле «{field}» должно быть от {lo} до {hi} (введено: {val}).",
            "binary_range": "Поле «{field}» должно быть 0 или 1 (введено: {val}).",
        },
        "kg": {
            "invalid_num": "«{field}» талаасында туура эмес сандык маани.",
            "age_range": "Жаш курак 18ден 120га чейин болушу керек (киргизилди: {val}). Модель чоңдор (18+) үчүн үйрөтүлгөн.",
            "age_extreme": "Өтө жогорку, бирок мүмкүн болгон жаш ({val} жаш) — 80+ тобуна киргизилди; жыйынтыкты дарыгер менен талкуулаңыз.",
            "bmi_range": "ИМТ 10дон 80 кг/м² чейин болушу керек (киргизилди: {val:.1f}). Бой/салмакты текшериңиз.",
            "bmi_extreme": "Өтө чекки, бирок мүмкүн болгон ИМТ ({val:.1f} кг/м²) — эсептөө жасалды, дарыгерге кайрылуу сунушталат.",
            "height_range": "Бой 100дөн 250 смге чейин болушу керек (киргизилди: {val}).",
            "weight_range": "Салмак 25тен 300 кгга чейин болушу керек (киргизилди: {val}).",
            "days_range": "«{field}» 0дөн 30 күнгө чейин болушу керек (киргизилди: {val}).",
            "scale_range": "«{field}» {lo}ден {hi}ге чейин болушу керек (киргизилди: {val}).",
            "binary_range": "«{field}» 0 же 1 болушу керек (киргизилди: {val}).",
        },
    }
    return templates.get(lang, templates["ru"])[key].format(**kwargs)


def validate_health_inputs(raw: dict[str, Any], lang: str = "ru") -> ValidationResult:
    """Validate user health questionnaire inputs and convert them into the 21 CDC BRFSS features."""
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, float] = {}

    # 1. Age (exact years -> BRFSS bracket 1..13)
    age_val, err = _parse_number(raw.get("age_years"), "Age", lang)
    if err:
        errors.append(err)
    else:
        assert age_val is not None
        if age_val < 18 or age_val > 120:
            errors.append(_msg(lang, "age_range", val=age_val))
        else:
            if age_val >= 85:
                warnings.append(_msg(lang, "age_extreme", val=int(round(age_val))))
            cleaned["Age"] = float(age_years_to_brfss_bracket(age_val))

    # 2. BMI (either direct BMI or derived from height_cm + weight_kg)
    bmi_val: float | None = None
    if raw.get("bmi") is not None:
        bmi_val, err = _parse_number(raw.get("bmi"), "BMI", lang)
        if err:
            errors.append(err)
    else:
        h_val, h_err = _parse_number(raw.get("height_cm"), "Height", lang)
        w_val, w_err = _parse_number(raw.get("weight_kg"), "Weight", lang)
        if h_err:
            errors.append(h_err)
        elif h_val is not None and not (100 <= h_val <= 250):
            errors.append(_msg(lang, "height_range", val=h_val))
        if w_err:
            errors.append(w_err)
        elif w_val is not None and not (25 <= w_val <= 300):
            errors.append(_msg(lang, "weight_range", val=w_val))
        if not errors and h_val is not None and w_val is not None:
            bmi_val = w_val / ((h_val / 100.0) ** 2)

    if bmi_val is not None:
        if bmi_val < 10.0 or bmi_val > 80.0:
            errors.append(_msg(lang, "bmi_range", val=bmi_val))
        else:
            if bmi_val < 15.0 or bmi_val > 50.0:
                warnings.append(_msg(lang, "bmi_extreme", val=bmi_val))
            cleaned["BMI"] = round(bmi_val, 1)

    # 3. Binary fields (0 or 1)
    binary_fields = [
        "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
        "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex",
    ]
    for field_name in binary_fields:
        val, err = _parse_number(raw.get(field_name, 0), field_name, lang)
        if err:
            errors.append(err)
        elif val not in (0.0, 1.0):
            errors.append(_msg(lang, "binary_range", field=field_name, val=val))
        else:
            cleaned[field_name] = float(int(val))

    # 4. Days fields (0..30)
    for field_name in ("MentHlth", "PhysHlth"):
        val, err = _parse_number(raw.get(field_name, 0), field_name, lang)
        if err:
            errors.append(err)
        elif val is not None and not (0.0 <= val <= 30.0):
            errors.append(_msg(lang, "days_range", field=field_name, val=val))
        else:
            assert val is not None
            cleaned[field_name] = float(int(round(val)))

    # 5. Ordinal scale fields
    ordinal_specs = [
        ("GenHlth", 1, 5),
        ("Education", 1, 6),
        ("Income", 1, 8),
    ]
    for field_name, lo, hi in ordinal_specs:
        val, err = _parse_number(raw.get(field_name, lo), field_name, lang)
        if err:
            errors.append(err)
        elif val is not None and not (lo <= val <= hi):
            errors.append(_msg(lang, "scale_range", field=field_name, lo=lo, hi=hi, val=val))
        else:
            assert val is not None
            cleaned[field_name] = float(int(round(val)))

    return ValidationResult(
        is_valid=len(errors) == 0,
        cleaned_features=cleaned if len(errors) == 0 else {},
        errors=errors,
        warnings=warnings,
    )


def validate_xray_image(image_bytes: bytes, lang: str = "ru") -> tuple[Image.Image | None, ImageCheckResult]:
    """Validate uploaded file and run lightweight OOD heuristics to catch non-X-ray images."""
    if not image_bytes:
        return None, ImageCheckResult(
            is_valid_image=False,
            is_likely_xray=False,
            error="Empty file uploaded.",
        )

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError):
        err_map = {
            "en": "Uploaded file is not a valid image (please upload a PNG or JPG chest X-ray).",
            "ru": "Загруженный файл не является корректным изображением (загрузите PNG или JPG снимок).",
            "kg": "Жүктөлгөн файл туура сүрөт эмес (PNG же JPG рентген сүрөтүн жүктөңүз).",
        }
        return None, ImageCheckResult(
            is_valid_image=False,
            is_likely_xray=False,
            error=err_map.get(lang, err_map["ru"]),
        )

    w, h = img.size
    if w < 64 or h < 64:
        err_map = {
            "en": f"Image resolution is too small ({w}x{h}px). Minimum is 64x64px.",
            "ru": f"Слишком маленькое разрешение изображения ({w}x{h}px). Минимум 64x64px.",
            "kg": f"Сүрөттүн өлчөмү өтө кичине ({w}x{h}px). Минималдуу өлчөм 64x64px.",
        }
        return None, ImageCheckResult(
            is_valid_image=False,
            is_likely_xray=False,
            error=err_map.get(lang, err_map["ru"]),
        )

    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)

    # Heuristic 1: Grayscale/colorfulness check (X-rays are monochrome / near-monochrome)
    rg = np.abs(arr[:, :, 0] - arr[:, :, 1])
    gb = np.abs(arr[:, :, 1] - arr[:, :, 2])
    rb = np.abs(arr[:, :, 0] - arr[:, :, 2])
    color_diff = (rg + gb + rb) / 3.0
    mean_color_diff = float(np.mean(color_diff))
    colorful_ratio = float(np.mean(color_diff > 18.0))

    # Heuristic 2: Contrast / blank check
    gray = np.mean(arr, axis=2)
    gray_std = float(np.std(gray))
    white_ratio = float(np.mean(gray > 240.0))
    black_ratio = float(np.mean(gray < 10.0))

    warnings: list[str] = []
    is_likely_xray = True

    if mean_color_diff > 12.0 or colorful_ratio > 0.12:
        is_likely_xray = False
        w_map = {
            "en": "The image contains substantial color and does not appear to be a standard grayscale chest X-ray.",
            "ru": "Изображение цветное и не похоже на стандартный рентгеновский снимок грудной клетки.",
            "kg": "Сүрөт түстүү болгондуктан стандарттуу көкүрөк рентгенине окшошпойт.",
        }
        warnings.append(w_map.get(lang, w_map["ru"]))

    if gray_std < 15.0 or white_ratio > 0.72 or black_ratio > 0.85:
        is_likely_xray = False
        w_map = {
            "en": "The image appears blank, overly bright (like a document/screenshot), or too low-contrast for a chest X-ray.",
            "ru": "Изображение пустое, слишком светлое (похоже на скриншот/текст) или имеет слишком низкий контраст для рентгена.",
            "kg": "Сүрөт бош, өтө ачык (скриншот/документке окшош) же рентген үчүн контрасты өтө төмөн.",
        }
        warnings.append(w_map.get(lang, w_map["ru"]))

    aspect = max(w / h, h / w)
    if aspect > 2.5:
        is_likely_xray = False
        w_map = {
            "en": "Unusual aspect ratio for a chest X-ray.",
            "ru": "Нестандартные пропорции для рентгеновского снимка грудной клетки.",
            "kg": "Көкүрөк рентгени үчүн стандарттуу эмес пропорция.",
        }
        warnings.append(w_map.get(lang, w_map["ru"]))

    return rgb, ImageCheckResult(
        is_valid_image=True,
        is_likely_xray=is_likely_xray,
        warnings=warnings,
        diagnostics={
            "width": float(w),
            "height": float(h),
            "mean_color_diff": round(mean_color_diff, 2),
            "colorful_ratio": round(colorful_ratio, 3),
            "gray_std": round(gray_std, 2),
            "white_ratio": round(white_ratio, 3),
        },
    )
