# Dataset Card — MedScreen AI

> **Privacy & Ethics Statement:** All datasets and documents used in MedScreen AI are publicly available, anonymized, and contain **no personal identifiable data (PII)**. MedScreen AI is strictly an informational and preventive screening prototype and does **not** provide medical diagnoses.

---

## 1. Tabular ML Dataset — Diabetes Health Indicators (CDC BRFSS 2015)

| Field | Details |
|---|---|
| **Dataset Name** | CDC Diabetes Health Indicators (BRFSS 2015) |
| **Source** | UCI Machine Learning Repository (ID #891) / Kaggle (`alexteboul/diabetes-health-indicators-dataset`) / U.S. Centers for Disease Control and Prevention (CDC) |
| **URL** | `https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators` |
| **License** | **CC BY 4.0** (UCI / public domain CDC BRFSS survey data) |
| **Size** | **253,680 rows**, **21 numeric/binary/ordinal features** |
| **Target Column** | `Diabetes_binary` (`0` = No diabetes, `1` = Prediabetes or diabetes; positive rate ≈ **13.9%**) |
| **Data Splits** | Stratified 70% Train / 15% Validation / 15% Test (`random_state=42`); preprocessing fitted strictly on training split |

### Limitations & Potential Bias (ML)
- **Geographic & Population Bias:** Collected via U.S. telephone surveys (BRFSS 2015); lifestyle baselines, healthcare access (`AnyHealthcare`, `Income`, `Education`), and BMI distributions may differ in Kyrgyzstan and Central Asia.
- **Self-Reported Survey Data:** Indicators such as `BMI`, `HighBP`, `Smoker`, and `PhysActivity` are self-reported rather than laboratory-measured, introducing recall and reporting bias.
- **Class Imbalance:** Only ~13.9% of records are positive (`Diabetes_binary = 1`). Therefore we evaluate using **ROC-AUC, PR-AUC, F1, Recall, and Confusion Matrices** rather than raw accuracy, and apply `class_weight="balanced"`.
- **Adult Scope Only:** Survey covers adults aged 18+; our app explicitly blocks inputs `< 18` or `> 120`.

---

## 2. Deep Learning Image Dataset — Chest X-Ray Images (Pneumonia)

| Field | Details |
|---|---|
| **Dataset Name** | Chest X-Ray Images (Pneumonia) — Kermany et al. (2018) |
| **Source** | Kaggle (`paultimothymooney/chest-xray-pneumonia`), originally Guangzhou Women and Children's Medical Center |
| **URL** | `https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia` |
| **License** | **CC BY 4.0** |
| **Size** | **5,856–5,863 anterior-posterior chest X-ray JPEG images** (Train / Val / Test) |
| **Target Classes** | Binary classification: `Normal` vs. `Pneumonia` (bacterial + viral combined) |
| **Model & Safety** | Fine-tuned `MobileNetV2` in Google Colab (`seed=42`), exported to `ONNX` (`~9 MB`) for fast CPU inference, paired with an OOD image sanity check (color/contrast/blank checks) and confidence threshold `< 0.65`. |

### Limitations & Potential Bias (DL)
- **Pediatric Cohort Bias:** The original dataset consists primarily of pediatric patients aged 1–5 years from a single medical center in Guangzhou, China. Performance on adult chest radiographs or scans from different X-ray machines may degrade.
- **Class Imbalance:** The training split contains roughly ~3× more `Pneumonia` images than `Normal` images; handled with class-weighted cross-entropy loss and validation monitoring.
- **Out-of-Distribution (OOD) Inputs:** Standard CNN classifiers can be overconfident on non-X-ray photos (e.g., selfies, memes, screenshots). We mitigate this with grayscale/contrast sanity checks + confidence threshold `< 0.65`, while still reminding users that AI screening cannot replace a radiologist.

---

## 3. RAG Knowledge Base — Official WHO Guidelines (EN / RU / KG)

| Field | Details |
|---|---|
| **Corpus Name** | MedScreen AI Curated WHO Preventive Health Corpus |
| **Source** | World Health Organization (WHO) official Fact Sheets & Guidelines (Diabetes, Hypertension, Obesity/BMI, Physical Activity 2020, Healthy Diet, Tobacco & Alcohol, Pneumonia, WHO PEN Primary Care, AI in Health Ethics) |
| **URLs** | `https://www.who.int/news-room/fact-sheets/detail/diabetes`, `.../pneumonia`, `.../hypertension`, `.../healthy-diet`, `.../obesity-and-overweight` |
| **License** | Public health educational summaries grounded in WHO open guidance (**CC BY-NC-SA 3.0 IGO**) |
| **Size** | **16 structured Markdown documents** (12 English, 2 Russian, 2 Kyrgyz) + **20 control Q&A pairs** (`data/rag_test_questions.json`) |
| **Runtime** | 100% local via **LM Studio** (`http://localhost:1234/v1`) for both embeddings and answer generation, with cosine similarity cutoff for honest "I don't know" refusals. |

### Limitations (RAG)
- Covers preventive screening, diagnostic cutoffs, lifestyle guidance, and emergency red flags only — intentionally excludes drug dosing, prescriptions, and unrelated medical specialties.
- Small local 3B–4B quantized LLMs have limited world knowledge and Kyrgyz fluency compared to frontier models; strict context grounding, trilingual WHO documents, and cross-lingual query translation mitigate this limitation.
