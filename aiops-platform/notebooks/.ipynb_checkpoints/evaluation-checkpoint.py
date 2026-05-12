import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pickle
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Professional style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'figure.dpi': 150
})

NAVY  = '#0D1B2A'
BLUE  = '#0066CC'
GREEN = '#00875A'
RED   = '#DC2626'
AMBER = '#D97706'

print("✅ Imports done")


#Cell 2 — Load everything:
python# Load datasets
df       = pd.read_csv('../data/dataset_with_clusters.csv')
df_raw   = pd.read_csv('../data/ITSM_Dataset.csv')
df_clean = pd.read_csv('../data/cleaned_dataset.csv')

# Load models
with open('../models/anomaly_classifier.pkl', 'rb') as f:
    clf = pickle.load(f)
with open('../models/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

print(f"✅ Dataset: {df.shape}")
print(f"✅ Models loaded")
#Cell 3 — Dataset overview:
pythonprint("═" * 50)
print("DATASET OVERVIEW")
print("═" * 50)
print(f"Total tickets       : {len(df):,}")
print(f"Normal tickets      : {(df['is_anomaly']==0).sum():,} ({(df['is_anomaly']==0).mean()*100:.1f}%)")
print(f"Anomalous tickets   : {(df['is_anomaly']==1).sum():,} ({(df['is_anomaly']==1).mean()*100:.1f}%)")
print(f"Features used       : {df.shape[1]}")
print(f"Clusters found      : {df['cluster'].nunique()}")
print()
print("Priority distribution:")
pm = {0:'Low', 1:'Medium', 2:'High', 3:'Critical'}
print(df['priority_label'].map(pm).value_counts())
#Cell 4 — Isolation Forest evaluation:
pythonfig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Isolation Forest — Anomaly Detection Results',
             fontsize=14, fontweight='bold', color=NAVY, y=1.02)

# Plot 1: Anomaly score distribution
ax = axes[0]
ax.hist(df[df['is_anomaly']==0]['anomaly_score'],
        bins=60, color=BLUE, alpha=0.6, label='Normal', density=True)
ax.hist(df[df['is_anomaly']==1]['anomaly_score'],
        bins=60, color=RED, alpha=0.8, label='Anomaly', density=True)
ax.axvline(x=0, color=AMBER, linestyle='--', linewidth=2, label='Decision boundary')
ax.set_xlabel('Anomaly Score')
ax.set_ylabel('Density')
ax.set_title('Anomaly Score Distribution')
ax.legend()

# Plot 2: Resolution time comparison
ax = axes[1]
normal_res  = df[df['is_anomaly']==0]['resolution_duration_hrs'].replace(-1, np.nan).dropna()
anomaly_res = df[df['is_anomaly']==1]['resolution_duration_hrs'].replace(-1, np.nan).dropna()

data   = [normal_res.clip(0, 1000), anomaly_res.clip(0, 1000)]
labels = ['Normal', 'Anomaly']
colors = [BLUE, RED]

bp = ax.boxplot(data, patch_artist=True, labels=labels,
                medianprops=dict(color='white', linewidth=2))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)

ax.set_ylabel('Resolution Time (hrs)')
ax.set_title('Resolution Time: Normal vs Anomaly')

# Add mean annotations
ax.annotate(f"Mean: {normal_res.mean():.1f}h",
            xy=(1, normal_res.mean()), xytext=(1.15, normal_res.mean()+50),
            fontsize=10, color=BLUE)
ax.annotate(f"Mean: {anomaly_res.mean():.0f}h",
            xy=(2, anomaly_res.mean()), xytext=(2.05, anomaly_res.mean()-80),
            fontsize=10, color=RED)

plt.tight_layout()
plt.savefig('../outputs/eval_isolation_forest.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"Normal  avg resolution : {normal_res.mean():.1f} hrs")
print(f"Anomaly avg resolution : {anomaly_res.mean():.0f} hrs")
print(f"Ratio                  : {anomaly_res.mean()/normal_res.mean():.0f}×")
#Cell 5 — K-Means evaluation:
pythonfig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('K-Means Clustering — Incident Grouping Results',
             fontsize=14, fontweight='bold', color=NAVY, y=1.02)

cluster_labels = {
    0: 'Critical\nAnomaly',
    1: 'Fast\nResolution',
    2: 'Unresolved\nGroup A',
    3: 'Unresolved\nGroup B'
}
cluster_colors = [RED, GREEN, BLUE, AMBER]

# Plot 1: Cluster sizes
ax = axes[0]
counts = df['cluster'].value_counts().sort_index()
bars = ax.bar(
    [cluster_labels[i] for i in counts.index],
    counts.values,
    color=cluster_colors, alpha=0.85, edgecolor='white', linewidth=1.5
)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
            f'{val:,}', ha='center', fontsize=11, fontweight='bold', color=NAVY)
ax.set_ylabel('Number of Tickets')
ax.set_title('Cluster Size Distribution')
ax.set_ylim(0, counts.max() * 1.15)

# Plot 2: Anomaly rate per cluster
ax = axes[1]
rates = (df.groupby('cluster')['is_anomaly'].mean() * 100).sort_index()
bars = ax.bar(
    [cluster_labels[i] for i in rates.index],
    rates.values,
    color=cluster_colors, alpha=0.85, edgecolor='white', linewidth=1.5
)
for bar, val in zip(bars, rates.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val:.1f}%', ha='center', fontsize=11,
            fontweight='bold', color=NAVY)
ax.set_ylabel('Anomaly Rate (%)')
ax.set_title('Anomaly Rate per Cluster')
ax.set_ylim(0, 115)

plt.tight_layout()
plt.savefig('../outputs/eval_kmeans.png', dpi=150, bbox_inches='tight')
plt.show()

# Summary table
print("\nCluster Summary:")
print("-" * 65)
print(f"{'Cluster':<10} {'Label':<22} {'Tickets':>8} {'Anomaly%':>10} {'Avg Res (hrs)':>14}")
print("-" * 65)
for i in range(4):
    cdf = df[df['cluster']==i]
    res = cdf['resolution_duration_hrs'].replace(-1, np.nan).mean()
    res_str = f"{res:.1f}" if not np.isnan(res) else "N/A"
    print(f"{i:<10} {cluster_labels[i].replace(chr(10),' '):<22} "
          f"{len(cdf):>8,} {cdf['is_anomaly'].mean()*100:>9.1f}% {res_str:>14}")
#Cell 6 — Classifier evaluation:
from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split

# Rebuild test set exactly as in training
onehot_cols  = [c for c in df.columns if any(
    c.startswith(p) for p in
    ['Status_','Source_','Topic_','Agent Group_','Product group_']
)]
struct_cols  = ['created_hour','created_dayofweek','created_month']
feat_cols    = struct_cols + onehot_cols

X_struct = csr_matrix(df[feat_cols].values.astype(float))
X_text   = tfidf.transform(df_raw['Incident Description'].fillna('unknown'))
X        = hstack([X_struct, X_text])
y        = df['is_anomaly']

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

y_pred  = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]

print("═" * 50)
print("ANOMALY CLASSIFIER — EVALUATION REPORT")
print("═" * 50)
print(f"Accuracy  : {(y_pred==y_test).mean()*100:.2f}%")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_proba):.4f}")
print()
print(classification_report(y_test, y_pred,
      target_names=['Normal', 'Anomaly']))
#Cell 7 — ROC curve:
pythonfpr, tpr, _ = roc_curve(y_test, y_proba)
auc_score   = roc_auc_score(y_test, y_proba)

precision, recall, _ = precision_recall_curve(y_test, y_proba)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Random Forest Anomaly Classifier — Performance Curves',
             fontsize=14, fontweight='bold', color=NAVY, y=1.02)

# ROC Curve
ax = axes[0]
ax.plot(fpr, tpr, color=BLUE, linewidth=2.5,
        label=f'ROC Curve (AUC = {auc_score:.4f})')
ax.plot([0,1], [0,1], color=RED, linestyle='--',
        linewidth=1.5, label='Random classifier')
ax.fill_between(fpr, tpr, alpha=0.08, color=BLUE)
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve')
ax.legend(loc='lower right')
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])

# Precision-Recall Curve
ax = axes[1]
ax.plot(recall, precision, color=GREEN, linewidth=2.5,
        label='Precision-Recall Curve')
ax.fill_between(recall, precision, alpha=0.08, color=GREEN)
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curve')
ax.legend()
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])

plt.tight_layout()
plt.savefig('../outputs/eval_roc_pr_curves.png', dpi=150, bbox_inches='tight')
plt.show()
#Cell 8 — Confusion matrix:
pythoncm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal','Anomaly'],
            yticklabels=['Normal','Anomaly'],
            linewidths=0.5, ax=ax,
            annot_kws={'size': 16, 'weight': 'bold'})
ax.set_title('Confusion Matrix — Anomaly Classifier',
             fontsize=14, fontweight='bold', color=NAVY, pad=15)
ax.set_ylabel('Actual Label', fontsize=12)
ax.set_xlabel('Predicted Label', fontsize=12)

plt.tight_layout()
plt.savefig('../outputs/eval_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"True Normal  (correct)      : {cm[0][0]:,}")
print(f"False Anomaly (false alarm) : {cm[0][1]:,}")
print(f"Missed Anomaly (dangerous)  : {cm[1][0]:,}")
print(f"True Anomaly  (correct)     : {cm[1][1]:,}")
print(f"\nRecall (anomaly detection)  : {cm[1][1]/(cm[1][0]+cm[1][1])*100:.1f}%")
print(f"Precision (when we flag it) : {cm[1][1]/(cm[0][1]+cm[1][1])*100:.1f}%")
#Cell 9 — Final summary:
pythonprint("═" * 55)
print("PROJECT RESULTS SUMMARY — AIOps Platform")
print("DXC Technology × OCP Group — Internship 2026")
print("═" * 55)

print("""
┌─────────────────────────────────────────────────────┐
│  MODEL 1 — Isolation Forest (Anomaly Detection)     │
│  • Scanned 100,000 tickets                          │
│  • Detected 5,000 anomalous tickets (5%)            │
│  • Anomalies take 1,400× longer to resolve          │
├─────────────────────────────────────────────────────┤
│  MODEL 2 — K-Means (Incident Clustering)            │
│  • Grouped tickets into 4 distinct clusters         │
│  • Cluster 0: 100% anomaly rate (most critical)     │
│  • Cluster 1: 1.8% anomaly rate (normal operations) │
├─────────────────────────────────────────────────────┤
│  MODEL 3 — Random Forest (Anomaly Classifier)       │
│  • Accuracy  : 96.21%                               │
│  • ROC-AUC   : 0.9428                               │
│  • Recall    : 86.6% (catches 866/1000 anomalies)   │
│  • Precision : 58.2%                                │
└─────────────────────────────────────────────────────┘
""")
print("✅ All outputs saved to outputs/ folder")
print("✅ Notebook ready for thesis documentation")