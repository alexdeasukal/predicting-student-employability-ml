# Predicting Student Employability Based on Mock Job Interview Performance Using Machine Learning Techniques

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Dataset: CC0 1.0](https://img.shields.io/badge/Dataset-CC0%201.0-lightgrey.svg)](https://www.kaggle.com/datasets/anashamoutni/students-employability-dataset)

> **Final Paper in Machine Learning (1st Semester, AY 2026–2027)**  
> **Authors:** Alexander L. Watiwat (Data Engineer / Project & Documentation Lead), Lyzander L. Laguerta (Analyst), Kim Christian L. Narzoles (Machine Learning Engineer)

---

## Overview

This repository implements an end-to-end, leak-free **10-stage Machine Learning Lifecycle (MLLC)** for predicting undergraduate student employability from standardized mock job interview evaluations, combining **Orange Data Mining** visual workflows, **scikit-learn** cross-validated pipelines, **K-Means** readiness tiering, a **FastAPI** inference microservice, **Population Stability Index (PSI)** drift monitoring, and the complete **IEEE Conference LaTeX** research manuscript.

### Key Findings
- **Deduplication & Leakage Prevention**: Auditing the 2,982-row raw benchmark dataset uncovered cyclical row replication. Strict feature-wise deduplication recovered **155 independent candidate profiles** (`80 Employable` [51.6%], `75 LessEmployable` [48.4%]) with zero missing values.
- **Soft Skills Dominate Academic Grades**: Statistical ranking (ANOVA $F$-test) confirmed that `manner_of_speaking` ($F = 8.68, p = 0.0037$) and `mental_alertness` ($F = 5.44, p = 0.0209$) strongly differentiate employability, whereas `student_performance_rating` ($F = 0.29, p = 0.5913$) exhibits academic ceiling effects.
- **Model Performance (`80/20` Stratified Split, `random_state=42`)**: **Tuned Logistic Regression** ($C = 0.1$, $L_2$ Ridge, `lbfgs`) achieved the strongest generalization on the unseen test partition ($N = 31$):
  - **Accuracy:** `0.645` (+12.9% above majority baseline)
  - **Precision:** `0.647` | **Recall:** `0.688` | **$F_1$-Score:** `0.667` | **ROC-AUC:** `0.644`
- **Evaluator Label Noise Diagnosis**: Error analysis identified **30 instances with identical 8-feature ratings but contradictory ground-truth labels**, explaining the empirical ceiling on deterministic accuracy and reinforcing advisory-only deployment.
- **Unsupervised Readiness Tiers**: K-Means clustering ($k = 3$) uncovered three objective candidate tiers: Foundational / Coaching-Priority (`30.3%`), Academically Strong / Transitional (`40.0%`), and Interview-Ready (`29.7%`).

---

## Repository Structure

```text
student-employability-ml/
├── app.py                                      # FastAPI REST inference microservice
├── requirements.txt                            # Python dependencies
├── LICENSE                                     # MIT License + CC0 1.0 dataset attribution
├── .gitignore                                  # Python, Jupyter, IDE, and LaTeX ignores
├── README.md                                   # Project documentation
├── data/
│   ├── Student-Employability-Datasets-Raw.xlsx # Original Excel benchmark dataset (2,982 rows)
│   ├── student_employability_raw.csv           # Raw CSV export (2,982 rows)
│   ├── student_employability_removed_dupli.csv # Deduplicated profiles with student_id (155 rows)
│   └── student_employability_cleaned.csv       # Clean modeling table with target column (155 rows)
├── notebooks/
│   ├── student_employability_lifecycle.ipynb   # Complete 10-stage MLLC notebook (Run-All verified)
│   └── student_employability_analysis.ipynb    # Structured EDA, ablation, clustering & fairness notebook
├── orange/
│   ├── student_employability_orange.ows        # Orange Data Mining EDA + 5-model canvas workflow
│   ├── train.csv                               # Stratified 80% training split for Orange
│   └── test.csv                                # Stratified 20% test split for Orange
├── models/
│   ├── student_employability_pipeline.joblib   # Serialized Tuned Logistic Regression pipeline
│   └── employability_classifier_pipeline.joblib# Alternative serialized pipeline from analysis notebook
├── figures/                                    # Generated EDA, confusion matrix & K-Means plots
│   ├── fig1_class_distribution.png
│   ├── fig2_performance_rating_boxplot.png
│   ├── fig3_correlation_heatmap.png
│   ├── fig4_communication_skills_share.png
│   ├── fig5_self_confidence_kde.png
│   ├── fig6_confusion_matrix.png
│   └── fig7_kmeans_elbow.png
└── paper/
    └── main.tex                                # Complete IEEEtran Conference paper (Sections I-X)
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Jupyter Notebooks
Open either notebook and select **Kernel → Restart & Run All**:
```bash
jupyter notebook notebooks/student_employability_lifecycle.ipynb
```

### 3. Launch the FastAPI Prediction Service
Start the REST API locally from the repository root:
```bash
uvicorn app:app --reload
```
Open interactive Swagger documentation at `http://127.0.0.1:8000/docs`, or send a sample inference request:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "general_appearance": 4,
    "manner_of_speaking": 5,
    "physical_condition": 4,
    "mental_alertness": 5,
    "self_confidence": 5,
    "ability_to_present_ideas": 4,
    "communication_skills": 5,
    "student_performance_rating": 5
  }'
```
Expected response:
```json
{
  "prediction": "Employable",
  "employable_probability": 0.642,
  "coaching_recommended": false
}
```

### 4. Open the Orange Data Mining Workflow
Open `orange/student_employability_orange.ows` in **Orange 3** to inspect the interactive EDA widgets (`Data Info`, `Data Table`, `Column Statistics`, `Rank`, `Distributions`, `Box Plot`, `Scatter Plot`, `PCA`) and model evaluation canvas (`Tree`, `Random Forest`, `Logistic Regression`, `Naive Bayes`, `kNN`, `Test and Score`, `Confusion Matrix`, `ROC Analysis`).

---

## Model Evaluation Summary (Held-Out Test Set, $N = 31$)

| Algorithm | Accuracy | Precision | Recall | $F_1$-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Tuned, $C=0.1$)** | **0.645** | **0.647** | **0.688** | **0.667** | **0.644** |
| Gaussian Naive Bayes | 0.613 | 0.700 | 0.438 | 0.538 | 0.610 |
| Decision Tree | 0.516 | 0.526 | 0.625 | 0.571 | 0.523 |
| $k$-NN ($k=3$, Euclidean) | 0.452 | 0.471 | 0.500 | 0.485 | 0.465 |
| Random Forest | 0.387 | 0.421 | 0.500 | 0.457 | 0.435 |

---

## Dataset Citation

- A. Hamoutni, *"Students' Employability Dataset - Philippines,"* Kaggle (CC0 1.0 Public Domain):  
  https://www.kaggle.com/datasets/anashamoutni/students-employability-dataset
