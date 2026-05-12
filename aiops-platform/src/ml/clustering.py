# src/ml/clustering.py
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import os

print("── Task 2.2: Incident Clustering ───────────────────────")

# ── 1. Load data ───────────────────────────────────────────────
df = pd.read_csv('data/dataset_with_anomalies.csv')
print(f"✅ Loaded: {df.shape}")

# ── 2. Select features for clustering ─────────────────────────
# We use all encoded categorical + time features
# Exclude target and anomaly columns
exclude_cols = ['priority_label', 'anomaly_flag', 'anomaly_score', 'is_anomaly']
feature_cols = [c for c in df.columns if c not in exclude_cols]

X = df[feature_cols].copy()
print(f"✅ Using {len(feature_cols)} features for clustering")

# ── 3. Scale features ──────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✅ Features scaled")

# ── 4. Find optimal number of clusters (Elbow Method) ─────────
print("⏳ Running elbow method (this may take 1-2 minutes)...")

inertias = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    print(f"   k={k} → inertia={km.inertia_:.0f}")

# ── 5. Plot elbow curve ────────────────────────────────────────
os.makedirs('outputs', exist_ok=True)

plt.figure(figsize=(8, 4))
plt.plot(list(k_range), inertias, marker='o', color='steelblue')
plt.title('Elbow Method — Optimal Number of Clusters')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.xticks(list(k_range))
plt.grid(True, alpha=0.3)
plt.savefig('outputs/elbow_curve.png', dpi=150)
print("✅ Elbow curve saved to outputs/elbow_curve.png")

# ── 6. Train final model with k=4 ─────────────────────────────
# We use k=4 because we have 4 priority levels — logical grouping
print("\n⏳ Training final KMeans with k=4...")
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)
print("✅ Clustering complete")

# ── 7. Analyze clusters ────────────────────────────────────────
print("\n── Cluster Analysis ─────────────────────────────────────")
for i in range(4):
    cluster_df = df[df['cluster'] == i]
    print(f"\nCluster {i} ({len(cluster_df)} tickets):")
    print(f"  Avg resolution time : {cluster_df['resolution_duration_hrs'].mean():.1f} hrs")
    print(f"  Avg response time   : {cluster_df['response_duration_hrs'].mean():.1f} hrs")
    print(f"  Anomaly rate        : {cluster_df['is_anomaly'].mean()*100:.1f}%")
    print(f"  Priority breakdown  : {cluster_df['priority_label'].value_counts().to_dict()}")

# ── 8. Visualize clusters using PCA ───────────────────────────
# PCA reduces 30 dimensions to 2 so we can plot it
print("\n⏳ Generating cluster visualization...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 6))
colors = ['#E24B4A', '#378ADD', '#1D9E75', '#EF9F27']
for i in range(4):
    mask = df['cluster'] == i
    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        c=colors[i],
        label=f'Cluster {i}',
        alpha=0.4,
        s=1
    )
plt.title('Incident Clusters (PCA visualization)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(markerscale=10)
plt.tight_layout()
plt.savefig('outputs/clusters_pca.png', dpi=150)
print("✅ Cluster plot saved to outputs/clusters_pca.png")

# ── 9. Save results ────────────────────────────────────────────
df.to_csv('data/dataset_with_clusters.csv', index=False)
print("✅ Saved to data/dataset_with_clusters.csv")

print("\n── Done ─────────────────────────────────────────────────")
