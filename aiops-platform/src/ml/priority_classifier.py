# src/ml/priority_classifier.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix
import matplotlib.pyplot as plt
import os, pickle

print("── Task 2.3c: Anomaly Binary Classifier ────────────────")

# ── 1. Load data ───────────────────────────────────────────────
df = pd.read_csv('data/dataset_with_clusters.csv')
df_raw = pd.read_csv('data/ITSM_Dataset.csv')
print(f"✅ Loaded: {df.shape}")

# ── 2. Target: is_anomaly (0=normal, 1=anomaly) ───────────────
y = df['is_anomaly']
print(f"✅ Target distribution: {y.value_counts().to_dict()}")
print(f"   Normal  : {(y==0).sum()} ({(y==0).mean()*100:.1f}%)")
print(f"   Anomaly : {(y==1).sum()} ({(y==1).mean()*100:.1f}%)")

# ── 3. Structured features ─────────────────────────────────────
structured_cols = ['created_hour', 'created_dayofweek', 'created_month']
onehot_cols = [c for c in df.columns if any(
    c.startswith(p) for p in
    ['Status_', 'Source_', 'Topic_', 'Agent Group_', 'Product group_']
)]
feature_cols = structured_cols + onehot_cols
X_structured = csr_matrix(df[feature_cols].values.astype(float))
print(f"✅ Structured features: {len(feature_cols)} columns")

# ── 4. TF-IDF on Incident Description ─────────────────────────
print("⏳ Building TF-IDF features...")
descriptions = df_raw['Incident Description'].fillna('unknown')
tfidf = TfidfVectorizer(
    max_features=300,
    stop_words='english',
    ngram_range=(1, 2)
)
X_text = tfidf.fit_transform(descriptions)
print(f"✅ TF-IDF shape: {X_text.shape}")

# ── 5. Combine features ────────────────────────────────────────
X = hstack([X_structured, X_text])
print(f"✅ Combined feature matrix: {X.shape}")

# ── 6. Train / test split ──────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"✅ Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── 7. Train Random Forest ─────────────────────────────────────
print("⏳ Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'  # handles 95/5 imbalance automatically
)
model.fit(X_train, y_train)
print("✅ Model trained")

# ── 8. Evaluate ────────────────────────────────────────────────
y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

accuracy = (y_pred == y_test).mean()
roc_auc  = roc_auc_score(y_test, y_proba)

print(f"\n✅ Accuracy : {accuracy*100:.2f}%")
print(f"✅ ROC-AUC  : {roc_auc:.4f}  ← main metric for imbalanced data")

print("\n── Classification Report ────────────────────────────────")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly']))

# ── 9. Confusion matrix ────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
print("── Confusion Matrix ─────────────────────────────────────")
print(f"  True Normal  (correct): {cm[0][0]}")
print(f"  False Anomaly (false alarm): {cm[0][1]}")
print(f"  Missed Anomaly (dangerous): {cm[1][0]}")
print(f"  True Anomaly  (correct): {cm[1][1]}")

os.makedirs('outputs', exist_ok=True)
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Confusion Matrix — Anomaly Detection Classifier')
plt.colorbar()
plt.xticks([0, 1], ['Normal', 'Anomaly'])
plt.yticks([0, 1], ['Normal', 'Anomaly'])
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i][j]),
                 ha='center', va='center',
                 color='white' if cm[i][j] > cm.max()/2 else 'black',
                 fontsize=14)
plt.tight_layout()
plt.savefig('outputs/anomaly_classifier_confusion.png', dpi=150)
print("✅ Confusion matrix saved")

# ── 10. Feature importance ─────────────────────────────────────
feature_names = feature_cols + tfidf.get_feature_names_out().tolist()
importances = pd.Series(
    model.feature_importances_,
    index=feature_names
).sort_values(ascending=False)

print("\n── Top 15 Most Important Features ──────────────────────")
print(importances.head(15))

plt.figure(figsize=(10, 6))
importances.head(15).plot(kind='barh', color='steelblue')
plt.title('Top 15 Features — Anomaly Classifier')
plt.xlabel('Importance Score')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('outputs/anomaly_classifier_features.png', dpi=150)
print("✅ Feature importance saved")

# ── 11. Save model ─────────────────────────────────────────────
os.makedirs('models', exist_ok=True)
with open('models/anomaly_classifier.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('models/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)
print("✅ Model saved to models/anomaly_classifier.pkl")

print("\n── Done ─────────────────────────────────────────────────")