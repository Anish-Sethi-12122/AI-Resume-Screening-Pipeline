# 🚀 AI Resume Screening Pipeline (ML Project)

An end-to-end machine learning pipeline that simulates how companies automate resume screening — from raw text to hiring decisions.

---

## 🔍 What this project does

This system takes a **raw resume** and:

1. 📂 Classifies it into a job category (HR, IT, Finance, etc.)
2. 📊 Extracts structured features from the resume
3. 🎯 Predicts whether the candidate should be shortlisted

---

## Code

Google Colab Notebook: [Link](https://colab.research.google.com/drive/1-3cVZ8-giTNAwSNNUu3CvJPTdU-wLTiP?usp=sharing)
## 🧠 Why this project is interesting

Most ML projects stop at model training.

This project goes further:

* ✅ Combines **NLP + structured ML models**
* ✅ Builds a **multi-stage pipeline**
* ✅ Simulates a **real hiring system**
* ✅ Includes **failure analysis of the full pipeline**

---

## 🏗️ Architecture

```
Resume Text
   ↓
[TF-IDF + Random Forest]
   ↓
Predicted Category
   ↓
[Feature Extraction Layer]
   ↓
Structured Features
   ↓
[Logistic Regression]
   ↓
Shortlisting Decision (Yes / No)
```

---

## 📊 Results

### Phase 1 — Resume Classification

* Model: Random Forest
* Accuracy: ~70% (24 classes)

### Phase 2 — Candidate Shortlisting

* Model: Logistic Regression
* Accuracy: ~90%

---

## ⚠️ Key Insight (Important)

When combined into a full pipeline:

* ❌ **99.4% candidates were rejected**
* ❌ Severe **distribution mismatch between datasets**
* ❌ Heuristic feature extraction caused unreliable predictions

👉 This project highlights a **real-world ML problem**:

> Good individual models ≠ good end-to-end system

---

## 🧪 What we learned

* Building ML pipelines is harder than training models
* Data distribution matters more than model choice
* Evaluation must be done at the **system level**, not just model level
* Feature engineering can break entire pipelines

---

## 🛠️ Tech Stack

* Python
* scikit-learn
* pandas / NumPy
* TF-IDF (NLP)
* Logistic Regression, Random Forest

---

## 📁 Project Structure

```
.
├── ARCHITECTURE.md
├── Project_Report.docx
└── README.md
```

---

## 🚀 Future Improvements

* Replace TF-IDF with BERT embeddings
* Train on a **unified dataset**
* Improve feature extraction using NLP tools
* Use role-specific job descriptions
* Deploy as a web app

---

## 📌 Note

This is a **learning project**, not a production-ready system.
The focus is on understanding ML pipelines, limitations, and real-world challenges.


> Built as part of a Machine Learning course project (Semester 2)

---

## Check this out

Enjoyed reading the README ?  
Make sure to check out the [Project Report](https://github.com/anish-sethi-12122/AI-Resume-Screening-Pipeline/blob/main/Project_Report.docx)

⭐ If you found this interesting, feel free to star the repo!
