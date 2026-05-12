# AIOps Platform — Intelligent IT Incident Management

**DXC Technology x OCP Group | Internship Project 2026**
**Author:** Achraf Achir
**Period:** March - June 2026

---

## Project Overview

Modern IT infrastructures generate millions of logs, metrics, and events daily.
IT teams at OCP Group face three critical problems:

- Alert fatigue: too many alerts, no automatic filtering
- Slow diagnosis: root cause identification takes hours manually
- Poor prioritization: critical incidents missed in the noise

This platform solves all three using Machine Learning and Big Data processing.

---

## Results Summary

| Model | Method | Key Result |
|---|---|---|
| Anomaly Detection | Isolation Forest | 5,000 anomalies - 281x longer resolution |
| Incident Clustering | K-Means k=4 | Cluster 0 = 100% anomaly concentration |
| Risk Classification | Random Forest | 96.21% accuracy - ROC-AUC 0.9428 |

---

## How to Run

1. pip install pandas numpy scikit-learn matplotlib seaborn streamlit plotly scipy
2. python src/processing/data_preprocessing.py
3. python src/ml/anomaly_detection.py
4. python src/ml/clustering.py
5. python src/ml/priority_classifier.py
6. python notebooks/evaluation.py
7. python -m streamlit run src/dashboard.py

---

## Key Findings

1. Anomalous tickets take 281x longer to resolve than normal ones
2. K-Means separated all anomalies into Cluster 0 with 100% anomaly rate
3. Priority column had no predictable signal - documented as data quality finding
4. Binary anomaly classification achieved ROC-AUC 0.9428 - production ready

---

## Technologies

- Language: Python 3.12
- ML: Scikit-learn, Isolation Forest, K-Means, Random Forest
- NLP: TF-IDF
- Dashboard: Streamlit, Plotly
- Big Data Architecture: Kafka, Spark, Hadoop, Elasticsearch

---

## Company

DXC Technology embedded at OCP Group Digital Corner, Khouribga, Morocco
