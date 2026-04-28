# 🏗️ System Architecture

## Overview

The AI-Powered Resume Screening System is a **modular, two-phase ML pipeline** that combines NLP-based resume classification with structured-feature-based candidate shortlisting.

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    AI Resume Screening Pipeline                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │              │    │              │    │                      │  │
│  │  INPUT:      │───►│  PHASE 1:    │───►│  OUTPUT:             │  │
│  │  Resume Text │    │  Category    │    │  Predicted Category  │  │
│  │              │    │  Prediction  │    │  (e.g., HR, IT)      │  │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│         │                                                           │
│         ▼                                                           │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                                                              │  │
│  │  BRIDGE: Feature Extraction Layer                            │  │
│  │  (Converts unstructured text → structured numerical features)│  │
│  │                                                              │  │
│  └──────────────────────────────────────────────────────────────┘  │
│         │                                                           │
│         ▼                                                           │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │              │    │              │    │                      │  │
│  │  INPUT:      │───►│  PHASE 2:    │───►│  OUTPUT:             │  │
│  │  Feature     │    │  Shortlisting│    │  Shortlisted (Yes)   │  │
│  │  Vector      │    │  Decision    │    │  Not Shortlisted (No)│  │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Phase 1: Resume Classification

### Purpose
Predict the job category (e.g., HR, IT, Finance, Engineering) from raw resume text.

### Data Flow

```
Raw Resume Text
    │
    ▼
Text Cleaning (regex-based)
    │  - Remove URLs, emails, special characters
    │  - Remove extra whitespace
    │  - Lowercase normalization
    ▼
TF-IDF Vectorization (max_features=5000)
    │
    ▼
Random Forest Classifier
    │  - n_estimators=200
    │  - max_depth=40
    │  - min_samples_split=5
    │  - min_samples_leaf=2
    ▼
Predicted Category (1 of 24 categories)
```

### Training Details
- **Dataset:** 2,484 resumes across 24 categories
- **Train/Test Split:** 80/20 (stratified)
- **Model Selection:** Compared Logistic Regression, Decision Tree, and Random Forest
- **Hyperparameter Tuning:** RandomizedSearchCV (5 iterations, 3-fold CV)
- **Final Accuracy:** ~70%

### Categories Supported
ACCOUNTANT, ADVOCATE, AGRICULTURE, APPAREL, ARTS, AUTOMOBILE, AVIATION, BANKING, BPO, BUSINESS-DEVELOPMENT, CHEF, CONSTRUCTION, CONSULTANT, DESIGNER, DIGITAL-MEDIA, ENGINEERING, FINANCE, FITNESS, HEALTHCARE, HR, INFORMATION-TECHNOLOGY, PUBLIC-RELATIONS, SALES, TEACHER

---

## Feature Extraction Layer (Bridge)

### Purpose
Convert unstructured resume text into structured numerical features compatible with the shortlisting model.

### Feature Engineering

| Feature | Method | Range |
|---------|--------|-------|
| `years_experience` | Regex: `(\d+)\s+year` → take max | 0–15 |
| `skills_match_score` | Cosine similarity (resume TF-IDF vs. job desc TF-IDF) × 100 | 0.5–100 |
| `education_level` | Keyword matching: PhD=3, Masters=2, Bachelors=1, High School=0 | 0–3 |
| `project_count` | Count occurrences of "project" in cleaned text | 0–25 |
| `resume_length` | Word count of cleaned resume | 150–900 |
| `github_activity` | Count "github" × 50 | 0–842 |

### Normalization
Features are aligned to Dataset 2's distribution ranges, then passed through `StandardScaler` (fitted on Dataset 2) before prediction.

---

## Phase 2: Candidate Shortlisting

### Purpose
Given structured candidate features, predict whether the candidate should be shortlisted.

### Data Flow

```
Structured Feature Vector [6 features]
    │
    ▼
StandardScaler (fitted on training data)
    │
    ▼
Logistic Regression
    │  - C=0.1
    │  - solver=lbfgs
    │  - penalty=l2
    │  - max_iter=3000
    ▼
Shortlisting Decision
    │  probability ≥ 0.5 → Shortlisted (1)
    │  probability < 0.5 → Not Shortlisted (0)
```

### Training Details
- **Dataset:** 30,000 structured records
- **Train/Test Split:** 80/20 (stratified)
- **Model Selection:** Compared Logistic Regression, Decision Tree, and Random Forest
- **Hyperparameter Tuning:** RandomizedSearchCV (5 iterations, 3-fold CV)
- **Final Accuracy:** ~90.43%

### Preprocessing Steps
1. Encode `education_level` (categorical → ordinal)
2. Encode `shortlisted` target (Yes→1, No→0)
3. Handle missing/unexpected values
4. Feature scaling via `StandardScaler`

---

## End-to-End Pipeline

### Combined Function: `full_pipeline(resume_text, job_desc)`

```python
def full_pipeline(resume_text: str, job_desc: str) -> tuple[str, int]:
    # Step 1: Predict category using Model 1
    category = predict_category(resume_text)
    
    # Step 2: Extract structured features
    raw_features = extract_features(resume_text, job_desc)
    
    # Step 3: Scale features using pre-fitted scaler
    features_scaled = scaler.transform([raw_features])
    
    # Step 4: Predict shortlisting decision using Model 2
    prob = model2.predict_proba(features_scaled)[0][1]
    prediction = int(prob >= 0.5)
    
    return category, prediction
```

---

## Design Decisions

### Why Two Separate Models?
- **Dataset 1** is unstructured text → best suited for NLP models (TF-IDF + classification)
- **Dataset 2** is structured numerical data → best suited for traditional ML models
- Combining them via a feature extraction bridge mirrors real-world modular ML system design

### Why Random Forest for Phase 1?
- Best accuracy among tested models for multi-class text classification
- Handles high-dimensional sparse data (TF-IDF) well
- Ensemble approach reduces overfitting

### Why Logistic Regression for Phase 2?
- Outperformed Decision Tree and Random Forest on structured data
- Features have largely linear relationships with the target
- Provides probabilistic output for threshold-based decisions
- Efficient and interpretable

---

## Evaluation Summary

| Component | Metric | Value |
|-----------|--------|-------|
| Phase 1 (Category) | Accuracy | ~70% |
| Phase 1 (Category) | Weighted F1 | 0.68 |
| Phase 2 (Shortlisting) | Accuracy | ~90.43% |
| Phase 2 (Shortlisting) | Precision (Shortlisted) | 0.93 |
| Phase 2 (Shortlisting) | Recall (Shortlisted) | 0.94 |
| Phase 2 (Shortlisting) | F1 (Shortlisted) | 0.93 |

---

## Detailed Limitations & Analysis

### Phase 1 — Resume Classification

#### Per-Category Performance Issues

The 24-class classification task is significantly hampered by **class imbalance** in the dataset of 2,484 resumes:

| Category | Recall | F1-Score | Issue |
|----------|--------|----------|-------|
| BPO | 0.00 | 0.00 | Zero recall — model cannot learn this class at all |
| AUTOMOBILE | ~0.14 | Very low | Only 7 test samples; nearly all misclassified |
| ARTS | ~0.19 | Low | Majority of ARTS resumes misclassified into other categories |
| APPAREL | ~0.32 | Low | Poor representation in training data |
| HR | ~1.00 | High | Well-represented, achieves near-perfect recall |
| INFORMATION-TECHNOLOGY | ~1.00 | High | Well-represented, achieves near-perfect recall |

**Root causes:**
- Average of only ~100 samples per category is insufficient for reliable text classification
- Overlapping vocabulary between related categories (e.g., ACCOUNTANT/FINANCE, BUSINESS-DEVELOPMENT/SALES)
- TF-IDF with `max_features=5000` may discard rare but discriminative terms
- Hyperparameter tuning yielded only marginal improvement (~68% → ~70.02%)

#### Text Preprocessing Limitations

- The regex-based cleaning (`clean_text`) removes URLs, emails, and special characters but does not perform:
  - Lemmatization or stemming
  - Stop-word removal
  - Named entity recognition
- These could improve the discriminative power of the TF-IDF features

---

### Phase 2 — Shortlisting Model

#### Dataset Imbalance

| Class | Count | Percentage |
|-------|-------|------------|
| Shortlisted (Yes) | 20,966 | ~69.9% |
| Not Shortlisted (No) | 9,034 | ~30.1% |

This imbalance means accuracy alone is not a reliable metric. The model could achieve ~70% accuracy by simply predicting "Yes" for everything.

#### Confusion Matrix Error Analysis

| | Predicted: Not Shortlisted | Predicted: Shortlisted |
|--|---------------------------|----------------------|
| **Actual: Not Shortlisted** | TN = 1,503 | FP = 304 |
| **Actual: Shortlisted** | FN = 270 | TP = 3,923 |

- **False Positives (304):** Unqualified candidates shortlisted → causes additional manual screening burden
- **False Negatives (270):** Qualified candidates missed → **the most critical error type** in recruitment, as it represents lost talent
- The model maintains a reasonable balance, but the 270 FN cases are a concern for production deployment

#### Why Logistic Regression Outperforms Random Forest Here

- Dataset 2 consists of **structured numerical features** with largely **linear relationships** to the target
- Feature scaling via `StandardScaler` improves Logistic Regression's convergence
- Random Forest (89.87%) and Decision Tree (86.63%) overfit to noise, while Logistic Regression (90.43%) generalizes better

---

### End-to-End Pipeline

#### Observed Pipeline Behavior

When the full pipeline was evaluated on 497 unseen resumes from Dataset 1:

```
============================================================
   📊 End-to-End Pipeline Results — 497 resumes
============================================================
   🎯 Category Accuracy (Phase 1) : 70.0%
   ✅ Shortlisted (Yes)           :    3  (0.6%)
   ❌ Not Shortlisted (No)        :  494  (99.4%)
============================================================
```

#### Category-wise Shortlisting Breakdown

| Category | Shortlisted | Rejected | Shortlisted % |
|----------|-------------|----------|---------------|
| CONSTRUCTION | 2 | 21 | 8.7% |
| INFORMATION-TECHNOLOGY | 1 | 35 | 2.8% |
| All other 20 categories | 0 | 438 | 0.0% |

This extreme conservatism (99.4% rejection rate) renders the pipeline unsuitable for real-world deployment in its current form.

#### Root Cause Analysis

1. **Distribution mismatch (primary cause):** The `extract_features()` function converts raw resume text into 6 numerical features using heuristics (regex, keyword counting, cosine similarity). These heuristically-extracted values do not match the statistical distributions of Dataset 2 that the Logistic Regression model was trained on. When these out-of-distribution features are passed through the `StandardScaler` (fitted on Dataset 2), they produce scaled values the model has never seen, leading to very low shortlisting probabilities.

2. **Single generic job description:** All 497 resumes (across 24 diverse categories like CHEF, ADVOCATE, FITNESS, etc.) are compared against one ML-focused job description. Non-tech resumes naturally produce very low cosine similarity scores, making shortlisting nearly impossible.

3. **Fixed decision threshold:** The pipeline uses `probability >= 0.5` as a hard cutoff. With out-of-distribution features, most predicted probabilities fall well below 0.5.

4. **Fragile feature extraction:**
   - `years_experience`: Relies on regex `(\d+)\s+year` which may miss varied phrasings
   - `project_count`: Simply counts the word "project" — inflated for some resumes, zero for others
   - `github_activity`: Counts "github" keyword × 50 — unreliable proxy for actual activity
   - `education_level`: Simple keyword matching that misses abbreviations and variations

5. **No ground-truth labels:** Dataset 1 does not contain shortlisting labels, so there is no way to quantitatively evaluate the end-to-end pipeline or tune it properly.

---

## Future Improvements

### Short-Term (Incremental)
- **Calibrate decision thresholds** using ROC/PR curves instead of fixed 0.5 cutoff
- **Use multiple role-specific job descriptions** matched to predicted categories
- **Improve feature extraction** with more robust NLP techniques (spaCy, regex patterns for varied phrasings)
- **Apply class weighting** or SMOTE to address imbalance in both datasets
- **Add stemming/lemmatization** to text preprocessing pipeline

### Medium-Term (Structural)
- **Use a unified dataset** linking resume text to shortlisting outcomes, eliminating distribution mismatch
- **Replace TF-IDF** with pre-trained embeddings (e.g., sentence-transformers, word2vec)
- **Implement cross-validation** across the full pipeline for more reliable performance estimates
- **Explore gradient boosting models** (XGBoost, LightGBM) as alternatives to Random Forest/Logistic Regression

### Long-Term (Production)
- **Deploy as a web application** using Streamlit, Flask, or FastAPI
- **Use transformer-based models** (BERT, RoBERTa) for resume understanding
- **Add human-in-the-loop feedback** for continuous model retraining
- **Implement model monitoring** to track prediction drift over time
- **Joint end-to-end training** instead of modular pipeline simulation
