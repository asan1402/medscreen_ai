"""Deep Learning Chest X-Ray screening engine (MobileNetV2 via lightweight ONNX Runtime)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import DL_CONFIDENCE_THRESHOLD, DL_MODEL_PATH
from src.guardrails import ImageCheckResult, validate_xray_image

try:
    import onnxruntime as ort
except ImportError:
    ort = None


CLASS_NAMES = ["Normal", "Pneumonia"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


@dataclass
class DLPredictionResult:
    is_valid_image: bool
    is_model_ready: bool
    predicted_class: str | None = None
    confidence: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)
    is_low_confidence: bool = True
    is_likely_xray: bool = False
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    display_message: str = ""
    summary_for_rag: str = ""
    diagnostics: dict[str, float] = field(default_factory=dict)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _preprocess_mobilenetv2(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # HWC
    chw = np.transpose(arr, (2, 0, 1))[None, ...]        # 1x3x224x224
    normalized = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return normalized.astype(np.float32)


class ChestXRayDLEngine:
    """Runs MobileNetV2 ONNX model on CPU with OOD heuristics and confidence thresholding."""

    def __init__(
        self,
        model_path: Path = DL_MODEL_PATH,
        confidence_threshold: float = DL_CONFIDENCE_THRESHOLD,
    ):
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.session = None
        self.input_name: str | None = None
        self._load()

    def _load(self) -> None:
        if ort is None or not self.model_path.exists():
            return
        try:
            self.session = ort.InferenceSession(
                str(self.model_path),
                providers=["CPUExecutionProvider"],
            )
            self.input_name = self.session.get_inputs()[0].name
        except Exception:
            self.session = None

    @property
    def is_ready(self) -> bool:
        return self.session is not None and self.input_name is not None

    def predict_bytes(
        self,
        image_bytes: bytes,
        lang: str = "ru",
        confidence_threshold: float | None = None,
    ) -> DLPredictionResult:
        threshold = confidence_threshold if confidence_threshold is not None else self.confidence_threshold
        img, check = validate_xray_image(image_bytes, lang=lang)

        if not check.is_valid_image or img is None:
            return DLPredictionResult(
                is_valid_image=False,
                is_model_ready=self.is_ready,
                error=check.error,
                display_message=check.error or "Invalid image.",
            )

        if not self.is_ready:
            not_ready_msg = {
                "en": (
                    "Chest X-Ray ONNX model is not loaded yet. Run `notebooks/MedScreen_AI_Colab_Pipeline.ipynb` "
                    "in Google Colab and place `chest_xray_mobilenetv2.onnx` into `models/`."
                ),
                "ru": (
                    "Модель анализа снимков ещё не загружена. Запустите `notebooks/MedScreen_AI_Colab_Pipeline.ipynb` "
                    "в Google Colab и скопируйте файл `chest_xray_mobilenetv2.onnx` в папку `models/`."
                ),
                "kg": (
                    "Рентген анализдөө модели али жүктөлө элек. Google Colab ичинде "
                    "`notebooks/MedScreen_AI_Colab_Pipeline.ipynb` файлын иштетип, `chest_xray_mobilenetv2.onnx` "
                    "файлын `models/` папкасына салыңыз."
                ),
            }
            return DLPredictionResult(
                is_valid_image=True,
                is_model_ready=False,
                is_likely_xray=check.is_likely_xray,
                warnings=check.warnings,
                diagnostics=check.diagnostics,
                display_message=not_ready_msg.get(lang, not_ready_msg["ru"]),
            )

        # If image clearly fails chest X-ray sanity heuristics (e.g., color photo of a cat, screenshot, blank)
        if not check.is_likely_xray:
            msg_map = {
                "en": (
                    "Low confidence / Unsupported image: the uploaded file does not look like a standard "
                    "chest X-ray. Please upload a valid grayscale frontal chest radiograph."
                ),
                "ru": (
                    "Низкая уверенность / Непрофильное изображение: загруженный файл не похож на стандартный "
                    "рентген грудной клетки. Пожалуйста, загрузите корректный рентгеновский снимок."
                ),
                "kg": (
                    "Төмөн ишеним / Туура эмес сүрөт: жүктөлгөн файл стандарттуу көкүрөк рентгенине окшошпойт. "
                    "Туура рентген сүрөтүн жүктөңүз."
                ),
            }
            return DLPredictionResult(
                is_valid_image=True,
                is_model_ready=True,
                predicted_class="Uncertain (Non-X-Ray)",
                confidence=0.0,
                probabilities={"Normal": 0.5, "Pneumonia": 0.5},
                is_low_confidence=True,
                is_likely_xray=False,
                warnings=check.warnings,
                diagnostics=check.diagnostics,
                display_message=msg_map.get(lang, msg_map["ru"]),
                summary_for_rag=(
                    "Uploaded image failed chest X-ray sanity check (non-X-ray / low confidence). "
                    "Do NOT treat this as a valid X-ray finding; advise uploading a proper chest radiograph."
                ),
            )

        # Run MobileNetV2 ONNX inference
        tensor = _preprocess_mobilenetv2(img)
        assert self.session is not None and self.input_name is not None
        logits = self.session.run(None, {self.input_name: tensor})[0][0]
        probs = _softmax(np.asarray(logits, dtype=np.float32))

        prob_normal = float(probs[0])
        prob_pneumonia = float(probs[1])
        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        is_low_conf = confidence < threshold
        warnings = list(check.warnings)

        if is_low_conf:
            low_msg = {
                "en": (
                    f"Low confidence ({confidence:.2f} < threshold {threshold:.2f}). "
                    f"Tentative class: {pred_class}, but the image may be ambiguous or out-of-distribution. "
                    "Do not rely on this result; consult a radiologist."
                ),
                "ru": (
                    f"Низкая уверенность модели ({confidence:.2f} < порог {threshold:.2f}). "
                    f"Предварительный класс: {pred_class}, однако снимок неоднозначен или нетипичен. "
                    "Не полагайтесь на этот результат — обратитесь к врачу-рентгенологу."
                ),
                "kg": (
                    f"Моделдин ишеними төмөн ({confidence:.2f} < чек {threshold:.2f}). "
                    f"Алдын ала класс: {pred_class}, бирок сүрөт так эмес же стандарттуу эмес. "
                    "Бул жыйынтыкка таянбаңыз — рентгенолог дарыгерге кайрылыңыз."
                ),
            }
            display_msg = low_msg.get(lang, low_msg["ru"])
            warnings.append(display_msg)
        else:
            ok_msg = {
                "en": (
                    f"Screening output: **{pred_class}** (confidence: **{confidence:.1%}**). "
                    "Informational screening only — clinical confirmation by a doctor is required."
                ),
                "ru": (
                    f"Результат скрининга: **{pred_class}** (уверенность: **{confidence:.1%}**). "
                    "Это не медицинский диагноз — требуется подтверждение врача."
                ),
                "kg": (
                    f"Скрининг жыйынтыгы: **{pred_class}** (ишенимдүүлүк: **{confidence:.1%}**). "
                    "Бул медициналык диагноз эмес — дарыгердин текшерүүсү зарыл."
                ),
            }
            display_msg = ok_msg.get(lang, ok_msg["ru"])

        summary_for_rag = (
            f"Chest X-Ray DL screening class: {pred_class}, confidence: {confidence:.2f} "
            f"(Normal={prob_normal:.2f}, Pneumonia={prob_pneumonia:.2f}), "
            f"low_confidence_flag={is_low_conf} (threshold={threshold:.2f})."
        )

        return DLPredictionResult(
            is_valid_image=True,
            is_model_ready=True,
            predicted_class=pred_class,
            confidence=confidence,
            probabilities={"Normal": prob_normal, "Pneumonia": prob_pneumonia},
            is_low_confidence=is_low_conf,
            is_likely_xray=True,
            warnings=warnings,
            diagnostics=check.diagnostics,
            display_message=display_msg,
            summary_for_rag=summary_for_rag,
        )
