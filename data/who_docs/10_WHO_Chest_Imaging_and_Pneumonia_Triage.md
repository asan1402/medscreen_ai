# WHO Guidance: Chest Radiography, AI Screening Limitations, and Clinical Confirmation

- **Source Organization:** World Health Organization (WHO)
- **Reference:** WHO Chest Radiography in Primary Care & Digital Health / AI Ethics Guidance (https://www.who.int/publications/i/item/9789240029200)
- **License / Usage:** Public health educational summary based on WHO guidance.

## Role of Chest X-Ray in Evaluating Pneumonia
Chest radiography (chest X-ray) is a widely used medical imaging tool that helps clinicians detect lung opacities, consolidation, fluid accumulation, or other abnormalities suggestive of pneumonia. However, chest X-rays must always be interpreted together with the patient's symptoms, physical examination (lung auscultation, respiratory rate, oxygen saturation), and laboratory findings.

## Limitations of Automated AI / Deep Learning Image Screening
WHO guidance on Artificial Intelligence in health emphasizes strict transparency and human oversight:
1. **Screening Is Not a Diagnosis:** An automated image classifier (such as a neural network predicting Normal vs. Pneumonia) is a decision-support or educational screening aid only — never a standalone clinical diagnosis.
2. **Dataset Bias and Generalizability:** Models trained on specific hospital datasets (such as pediatric chest X-ray cohorts) may behave differently on adult radiographs, different X-ray machines, rotated projections, or low-quality scans.
3. **Out-of-Distribution Images & Low Confidence:** If an uploaded image is not a valid frontal chest radiograph (e.g., a regular photo, blurry scan, or screenshot) or if model confidence falls below a safety threshold (for example, < 0.65), the result must be treated as **unreliable / inconclusive**.
4. **False Negatives and False Positives:** Early pneumonia may not yet appear clearly on an X-ray, and other conditions (such as fluid overload, scarring, or bronchitis) can mimic pneumonia shadows.

## Recommended Next Steps After Any X-Ray Screening Output
- **If the screening suggests possible Pneumonia:** Seek timely evaluation from a qualified physician or radiologist, especially if you have fever, cough, chest pain, or shortness of breath.
- **If the screening shows Normal, but you still feel unwell:** Do NOT ignore symptoms — consult a doctor, because a normal screening output cannot rule out infection.
- **If confidence is low or the image is flagged as unsupported:** Re-upload a clear standard chest radiograph or bring your original scan directly to your doctor.
