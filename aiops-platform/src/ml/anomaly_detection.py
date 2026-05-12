# src/ml/anomaly_detection.py
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os

print("── Task 2.1: Anomaly Detection ─────────────────────────")

# ── 1. Load cleaned data ───────────────────────────────────────
df = pd.read_csv('data/cleaned_dataset.csv')
print(f"✅ Loaded cleaned dataset: {df.shape}")

# ── 2. Select features for anomaly detection ──────────────────
# We focus on time-based features — anomalies show up here most
features = [
    'response_duration_hrs',
    'resolution_duration_hrs',
    'resolved_before_sla',
    'created_hour',
    'created_dayofweek',
    'created_month'
]

X = df[features].copy()
print(f"✅ Features selected: {features}")

# ── 3. Scale the features ──────────────────────────────────────
# Isolation Forest works better when all values are on same scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✅ Features scaled")

# ── 4. Train Isolation Forest ──────────────────────────────────
# contamination = expected % of anomalies in the dataset
# 0.05 means we expect ~5% of tickets to be anomalies
model = IsolationForest(
    n_estimators=100,      # number of trees
    contamination=0.05,    # 5% anomaly rate
    random_state=42,       # reproducible results
    n_jobs=-1              # use all CPU cores
)

model.fit(X_scaled)
print("✅ Isolation Forest trained")

# ── 5. Predict anomalies ───────────────────────────────────────
# Output: 1 = normal, -1 = anomaly
df['anomaly_flag'] = model.predict(X_scaled)
df['anomaly_score'] = model.decision_function(X_scaled)

# Convert to readable format: 1 = anomaly, 0 = normal
df['is_anomaly'] = (df['anomaly_flag'] == -1).astype(int)

anomaly_count = df['is_anomaly'].sum()
print(f"✅ Anomalies detected: {anomaly_count} ({anomaly_count/len(df)*100:.1f}%)")

# ── 6. Analyze anomalies ───────────────────────────────────────
anomalies = df[df['is_anomaly'] == 1]
normal    = df[df['is_anomaly'] == 0]

print("\n── Anomaly vs Normal Comparison ────────────────────────")
print(f"Avg resolution time (normal)  : {normal['resolution_duration_hrs'].mean():.1f} hrs")
print(f"Avg resolution time (anomaly) : {anomalies['resolution_duration_hrs'].mean():.1f} hrs")
print(f"Avg response time   (normal)  : {normal['response_duration_hrs'].mean():.1f} hrs")
print(f"Avg response time   (anomaly) : {anomalies['response_duration_hrs'].mean():.1f} hrs")

# ── 7. Save results ────────────────────────────────────────────
os.makedirs('data', exist_ok=True)
df.to_csv('data/dataset_with_anomalies.csv', index=False)
print("\n✅ Saved to data/dataset_with_anomalies.csv")

# ── 8. Plot anomaly scores ────────────────────────────────────
os.makedirs('outputs', exist_ok=True)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(df['anomaly_score'], bins=50, color='steelblue', edgecolor='white')
plt.axvline(x=0, color='red', linestyle='--', label='Decision boundary')
plt.title('Anomaly Score Distribution')
plt.xlabel('Anomaly Score (lower = more anomalous)')
plt.ylabel('Count')
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(
    df['resolution_duration_hrs'].clip(-1, 2000),
    df['response_duration_hrs'].clip(-1, 500),
    c=df['is_anomaly'],
    cmap='coolwarm',
    alpha=0.3,
    s=1
)
plt.title('Normal vs Anomalous Tickets')
plt.xlabel('Resolution Duration (hrs)')
plt.ylabel('Response Duration (hrs)')

plt.tight_layout()
plt.savefig('outputs/anomaly_detection.png', dpi=150)
print("✅ Plot saved to outputs/anomaly_detection.png")

print("\n── Done ─────────────────────────────────────────────────")