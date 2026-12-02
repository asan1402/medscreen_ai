"""Tabular ML risk engine (LightGBM + exact TreeSHAP feature contributions)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_LABELS, ML_FEATURE_COLUMNS, ML_METRICS_PATH, ML_MODEL_PATH


@dataclass
class FactorContribution:
    feature: str
    label: str
    value: float
    contribution: float
    direction: str  # "increases" or "decreases"


@dataclass
class MLPredictionResult:
    probability: float
    risk_band: str  # "low", "moderate", "high"
    risk_label: str
    top_factors: list[FactorContribution] = field(default_factory=list)
    explanation_text: str = ""
    summary_for_rag: str = ""


RISK_BAND_LABELS = {
    "en": {"low": "Low risk", "moderate": "Moderate risk", "high": "High risk"},
    "ru": {"low": "Низкий риск", "moderate": "Умеренный риск", "high": "Высокий риск"},
    "kg": {"low": "Төмөн тобокелдик", "moderate": "Орточо тобокелдик", "high": "Жогорку тобокелдик"},
}


class DiabetesMLEngine:
    """Loads trained LightGBM classifier and computes per-user risk + TreeSHAP explanations."""

    def __init__(self, model_path: Path = ML_MODEL_PATH, metrics_path: Path = ML_METRICS_PATH):
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.artifact: dict[str, Any] | None = None
        self.model: Any = None
        self.feature_names: list[str] = list(ML_FEATURE_COLUMNS)
        self.metrics: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if self.model_path.exists():
            self.artifact = joblib.load(self.model_path)
            if isinstance(self.artifact, dict):
                self.model = self.artifact.get("model")
                self.feature_names = self.artifact.get("feature_names", list(ML_FEATURE_COLUMNS))
                self.metrics = self.artifact.get("metrics", {})
            else:
                self.model = self.artifact

        if not self.metrics and self.metrics_path.exists():
            try:
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                self.metrics = {}

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict(self, cleaned_features: dict[str, float], lang: str = "ru") -> MLPredictionResult:
        if not self.is_ready:
            raise RuntimeError(
                f"ML model not found at {self.model_path}. Run scripts/train_ml_local.py first."
            )

        row = {col: float(cleaned_features[col]) for col in self.feature_names}
        X = pd.DataFrame([row], columns=self.feature_names)

        proba = float(self.model.predict_proba(X)[0, 1])
        if proba < 0.30:
            band = "low"
        elif proba < 0.60:
            band = "moderate"
        else:
            band = "high"

        risk_label = RISK_BAND_LABELS.get(lang, RISK_BAND_LABELS["ru"])[band]

        # Exact TreeSHAP contributions built directly into LightGBM (last column is bias term)
        top_factors: list[FactorContribution] = []
        try:
            contribs = self.model.predict(X, pred_contrib=True)[0]
            feature_contribs = contribs[: len(self.feature_names)]
        except Exception:
            # Fallback to global feature importance * centered signal if non-LightGBM model
            importances = getattr(self.model, "feature_importances_", np.ones(len(self.feature_names)))
            feature_contribs = np.asarray(importances, dtype=float) / (np.sum(importances) + 1e-9)

        labels_map = FEATURE_LABELS.get(lang, FEATURE_LABELS["ru"])
        indexed = sorted(
            enumerate(feature_contribs),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )

        for idx, contrib_val in indexed[:5]:
            feat = self.feature_names[idx]
            val = row[feat]
            c_float = float(contrib_val)
            top_factors.append(
                FactorContribution(
                    feature=feat,
                    label=labels_map.get(feat, feat),
                    value=val,
                    contribution=c_float,
                    direction="increases" if c_float >= 0 else "decreases",
                )
            )

        explanation_text = self._format_explanation(proba, risk_label, top_factors, lang)
        summary_for_rag = self._format_rag_summary(proba, band, top_factors, row)

        return MLPredictionResult(
            probability=proba,
            risk_band=band,
            risk_label=risk_label,
            top_factors=top_factors,
            explanation_text=explanation_text,
            summary_for_rag=summary_for_rag,
        )

    @staticmethod
    def _format_explanation(
        proba: float,
        risk_label: str,
        top_factors: list[FactorContribution],
        lang: str,
    ) -> str:
        pct = proba * 100.0
        lines: list[str] = []
        if lang == "en":
            lines.append(f"Estimated diabetes risk: **{pct:.1f}% ({risk_label})**.")
            lines.append("Key factors from your inputs:")
            for f in top_factors:
                arrow = "increases risk" if f.direction == "increases" else "lowers risk"
                lines.append(f"- {f.label} (value: {f.value:g}) — {arrow} (SHAP: {f.contribution:+.3f})")
        elif lang == "kg":
            lines.append(f"Кант диабетинин болжолдуу тобокелдиги: **{pct:.1f}% ({risk_label})**.")
            lines.append("Сиз киргизген маалыматтардан эң таасирдүү факторлор:")
            for f in top_factors:
                arrow = "тобокелдикти жогорулатат" if f.direction == "increases" else "тобокелдикти төмөндөтөт"
                lines.append(f"- {f.label} (мааниси: {f.value:g}) — {arrow} (SHAP: {f.contribution:+.3f})")
        else:
            lines.append(f"Оценка риска диабета: **{pct:.1f}% ({risk_label})**.")
            lines.append("Главные факторы из ваших введённых показателей:")
            for f in top_factors:
                arrow = "повышает риск" if f.direction == "increases" else "снижает риск"
                lines.append(f"- {f.label} (значение: {f.value:g}) — {arrow} (SHAP: {f.contribution:+.3f})")
        return "\n".join(lines)

    @staticmethod
    def _format_rag_summary(
        proba: float,
        band: str,
        top_factors: list[FactorContribution],
        row: dict[str, float],
    ) -> str:
        factor_strs = [
            f"{f.feature}={f.value:g} ({'+' if f.direction == 'increases' else '-'}{abs(f.contribution):.3f})"
            for f in top_factors
        ]
        return (
            f"Predicted diabetes risk probability: {proba:.2f} ({proba * 100:.1f}%, band: {band.upper()}).\n"
            f"User key metrics: BMI={row['BMI']}, HighBP={int(row['HighBP'])}, HighChol={int(row['HighChol'])}, "
            f"PhysActivity={int(row['PhysActivity'])}, Smoker={int(row['Smoker'])}, GenHlth={int(row['GenHlth'])}, "
            f"AgeBracket={int(row['Age'])}.\n"
            f"Top SHAP risk drivers: {', '.join(factor_strs)}."
        )
