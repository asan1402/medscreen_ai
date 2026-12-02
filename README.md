# MedScreen AI — Preventive Health Screening Assistant

**MedScreen AI** is a unified, locally hosted preventive health screening web application built with **Streamlit** that connects three AI modules into one coherent response:

1. **Tabular ML (`LightGBM`)**: Estimates adult diabetes risk on the **CDC BRFSS 2015 Diabetes Health Indicators** dataset (253,680 rows, 21 features, UCI #891, CC BY 4.0) and explains **why** via exact per-patient **TreeSHAP** factor contributions.
2. **Deep Learning (`MobileNetV2` via `ONNX Runtime`)**: Screens chest X-ray images (`Normal` vs `Pneumonia`, trained in Google Colab on Kermany et al. Chest X-Ray dataset, CC BY 4.0) with **non-X-ray OOD checks** and a **confidence threshold (`< 0.65`)**.
3. **Local RAG via LM Studio (`http://localhost:1234/v1`)**: Retrieves grounded guidance from **16 WHO documents (EN / RU / KG)** using **LM Studio Embeddings** and generates sourced, integrated answers using a **local open LLM in LM Studio** (zero cloud APIs).

> **Medical Disclaimer:** MedScreen AI is strictly for educational and preventive informational screening. It does **not** diagnose medical conditions or prescribe treatment.

---

## Project Structure

```text
medscreenproj/
├── app.py                                    # Main Streamlit web app (RU / KG / EN)
├── dataset_card.md                           # One-page Dataset Card (sources, licenses, bias)
├── requirements.txt                          # Lightweight CPU dependencies
├── src/
│   ├── config.py                             # Paths, LM Studio settings, feature labels, thresholds
│   ├── guardrails.py                         # Input validation (age=-5), prompt injection defense, image checks
│   ├── prompts.py                            # Grounded multilingual system & integration prompts
│   ├── ml_engine.py                          # LightGBM inference + TreeSHAP explanations
│   ├── dl_engine.py                          # ONNX MobileNetV2 inference + confidence threshold
│   └── rag_engine.py                         # 100% LM Studio RAG (embeddings + retrieval + generation)
├── data/
│   ├── who_docs/                             # 16 WHO guideline docs (EN + RU + KG)
│   └── rag_test_questions.json               # 20 control Q&A pairs (in-docs + "I don't know" tests)
├── models/
│   ├── diabetes_lgbm.joblib                  # Trained LightGBM diabetes risk model
│   ├── ml_metrics.json                       # Baseline vs RF vs LightGBM benchmark + slices
│   └── chest_xray_mobilenetv2.onnx           # Exported from Colab notebook (place here after Colab run)
├── scripts/
│   ├── train_ml_local.py                     # Download UCI #891 & train/compare ML models locally
│   ├── build_rag_index.py                    # Index data/who_docs via LM Studio /v1/embeddings
│   ├── evaluate_rag.py                       # Run all 20 RAG control questions -> rag_test_results.md
│   └── test_10_missions.py                   # Automated self-test for all 10 Client Day missions
└── notebooks/
    └── MedScreen_AI_Colab_Pipeline.ipynb     # Full reproducible Colab pipeline (seed=42, ML + DL)
```

---

## Quickstart Guide (for Every Team Member)

### Step 1: Set Up LM Studio (Required for RAG)
1. Download and install the regular **LM Studio** app from [lmstudio.ai](https://lmstudio.ai) (not Bionic).
2. Inside LM Studio **Discover / Search**, download **two models** suited for a 16 GB RAM laptop:
   - **Chat LLM (pick one):** `Qwen3 4B (Q4_K_M)` *(recommended for RU/KG/EN)* or `Gemma 3 4B (Q4_K_M)` or `Qwen2.5 3B Instruct (Q4_K_M)`.
   - **Embeddings (pick one):** `nomic-embed-text-v1.5` *(or `bge-m3` Q4 for extra multilingual recall)*.
3. Open the **Developer** tab in LM Studio:
   - Load **both** the Chat LLM and the Embedding model.
   - Click **Start Server** — verify it runs at `http://localhost:1234/v1`.

### Step 2: Set Up Python Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Step 3: Train ML Model (already automated, ~25 seconds)
```powershell
.\.venv\Scripts\python.exe scripts\train_ml_local.py
```

### Step 4: Build RAG Index via LM Studio
*(Make sure LM Studio server is running with your embedding model loaded)*
```powershell
.\.venv\Scripts\python.exe scripts\build_rag_index.py
```

### Step 5: Train DL Model in Google Colab & Add ONNX Weights
1. Open `notebooks/MedScreen_AI_Colab_Pipeline.ipynb` in **Google Colab** (Runtime → Change runtime type → **T4 GPU**).
2. Run all cells top-to-bottom (`SEED = 42`).
3. Download the exported `chest_xray_mobilenetv2.onnx` file (~9 MB) from Colab and place it in `models/chest_xray_mobilenetv2.onnx`.

### Step 6: Launch the Web App
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Verification & Evaluation Scripts

- **Run all 20 RAG control questions** (creates `rag_test_results.md` deliverable):
  ```powershell
  .\.venv\Scripts\python.exe scripts\evaluate_rag.py
  ```
- **Run 10 Client Day Missions self-test**:
  ```powershell
  .\.venv\Scripts\python.exe scripts\test_10_missions.py
  ```
