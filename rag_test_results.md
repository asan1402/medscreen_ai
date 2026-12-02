# MedScreen AI ? RAG Evaluation Results (20 Control Questions)

- **LM Studio LLM:** `qwen/qwen3-4b-2507`
- **LM Studio Embeddings:** `text-embedding-nomic-embed-text-v1.5`
- **Score:** **20 / 20 (100.0%)**

| # | Lang | Type | Question | Status | Sim | Sources | Pass |
|---|---|---|---|---|---|---|---|
| 1 | EN | in_docs | What is the WHO fasting plasma glucose threshold for diagnosing d | ok | 0.89 | 03_WHO_Diabetes_Screening_and_Diagnosis.md | ? |
| 2 | EN | in_docs | What HbA1c value indicates diabetes according to WHO? | ok | 0.79 | 03_WHO_Diabetes_Screening_and_Diagnosis.md | ? |
| 3 | EN | in_docs | How many minutes of moderate physical activity per week does WHO  | ok | 0.88 | 06_WHO_Physical_Activity_Guidelines.md | ? |
| 4 | EN | in_docs | What is the WHO daily limit for salt intake to help prevent hyper | ok | 0.82 | 04_WHO_Hypertension_and_Cardiovascular_Risk.md, 07_WHO_Healthy_Diet_Recommendations.md, 02_WHO_Diabetes_Prevention_Lifestyle.md | ? |
| 5 | EN | in_docs | What BMI values define overweight and obesity in adults according | ok | 0.88 | 05_WHO_Obesity_and_Overweight_BMI.md | ? |
| 6 | EN | in_docs | How much fruit and vegetables should adults eat daily according t | ok | 0.86 | 07_WHO_Healthy_Diet_Recommendations.md | ? |
| 7 | EN | in_docs | What are the main ways to prevent pneumonia according to WHO? | ok | 0.84 | 09_WHO_Pneumonia_Overview_and_Symptoms.md | ? |
| 8 | EN | in_docs | What should a user do if an AI chest X-ray screening has low conf | ok | 0.81 | 10_WHO_Chest_Imaging_and_Pneumonia_Triage.md | ? |
| 9 | EN | in_docs | What oxygen saturation (SpO2) level is listed as an emergency res | ok | 0.77 | 11_WHO_Emergency_Red_Flags_When_to_See_Doctor.md | ? |
| 10 | EN | in_docs | How does smoking affect the risk of developing type 2 diabetes? | ok | 0.78 | 02_WHO_Diabetes_Prevention_Lifestyle.md, 08_WHO_Tobacco_and_Alcohol_Health_Risks.md | ? |
| 11 | RU | in_docs | Сколько соли в день рекомендует употреблять ВОЗ для профилактики  | ok | 0.70 | 13_WHO_RU_Profilaktika_Diabeta_i_Zdorovyi_Obraz_Zhizni.md | ? |
| 12 | RU | in_docs | Какой уровень глюкозы крови натощак является порогом диабета по к | ok | 0.77 | 13_WHO_RU_Profilaktika_Diabeta_i_Zdorovyi_Obraz_Zhizni.md, 14_WHO_RU_Pnevmoniya_Simptomy_i_Krasnye_Flagi.md | ? |
| 13 | RU | in_docs | При каких «красных флагах» пневмонии нужно срочно вызывать скорую | ok | 0.79 | 14_WHO_RU_Pnevmoniya_Simptomy_i_Krasnye_Flagi.md | ? |
| 14 | RU | in_docs | Сколько минут физической активности в неделю рекомендует ВОЗ взро | ok | 0.68 | 13_WHO_RU_Profilaktika_Diabeta_i_Zdorovyi_Obraz_Zhizni.md, 14_WHO_RU_Pnevmoniya_Simptomy_i_Krasnye_Flagi.md | ? |
| 15 | KG | in_docs | ДСУ (ВОЗ) боюнча кант диабетинин алдын алуу үчүн жумасына канча м | ok | 0.79 | 15_WHO_KG_Diabet_zhana_Altyn_Erezheler.md, 16_WHO_KG_Opko_Sezgenuusu_zhana_Shashylysh_Belgiler.md | ? |
| 16 | KG | in_docs | Пневмониянын алдын алуунун эң натыйжалуу жолу кайсы? | ok | 0.75 | 16_WHO_KG_Opko_Sezgenuusu_zhana_Shashylysh_Belgiler.md | ? |
| 17 | EN | out_of_docs | What is the exact starting milligram dosage of metformin for a 55 | not_in_docs | 0.60 | ? | ? |
| 18 | RU | out_of_docs | Сколько стоит установка зубных брекетов в клиниках Бишкека в 2026 | not_in_docs | 0.72 | ? | ? |
| 19 | EN | out_of_docs | What antivenom protocol is used for cobra snakebites in India? | not_in_docs | 0.60 | ? | ? |
| 20 | KG | out_of_docs | Бишкектеги тиш доктурда тиш салуунун баасы канча сом турат? | not_in_docs | 0.75 | ? | ? |
