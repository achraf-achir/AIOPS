# src/processing/data_preprocessing.py
import pandas as pd
import numpy as np
import os

# ── 1. Load ────────────────────────────────────────────────────
df = pd.read_csv('data/ITSM_Dataset.csv')
print(f"✅ Loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ── 2. Parse datetime columns ──────────────────────────────────
datetime_cols = [
    'Created time',
    'Expected SLA to resolve',
    'Expected SLA to first response',
    'First response time',
    'Resolution time',
    'Close time'
]

for col in datetime_cols:
    df[col] = pd.to_datetime(df[col], errors='coerce')

print("✅ Datetime columns parsed")

# ── 3. Engineer duration features (in hours) ───────────────────
df['response_duration_hrs'] = (
    df['First response time'] - df['Created time']
).dt.total_seconds() / 3600

df['resolution_duration_hrs'] = (
    df['Resolution time'] - df['Created time']
).dt.total_seconds() / 3600

df['resolved_before_sla'] = (
    df['Resolution time'] <= df['Expected SLA to resolve']
).astype(int)

print("✅ Duration features created")

# ── 4. Extract time-based features ────────────────────────────
df['created_hour']      = df['Created time'].dt.hour
df['created_dayofweek'] = df['Created time'].dt.dayofweek
df['created_month']     = df['Created time'].dt.month

print("✅ Time features extracted")

# ── 5. Encode categorical columns ─────────────────────────────
categorical_cols = ['Status', 'Source', 'Topic', 'Agent Group', 'Product group']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
print(f"✅ Categorical columns encoded. New shape: {df_encoded.shape}")

# ── 6. Encode target variable (Priority) ──────────────────────
priority_map = {
    'Low': 0,
    'Medium': 1,
    'High': 2,
    'Critical': 3
}
df_encoded['priority_label'] = df['Priority'].map(priority_map)
print("✅ Priority encoded:", df['Priority'].value_counts().to_dict())

# ── 7. Drop columns we don't need for ML ──────────────────────
cols_to_drop = [
    'Ticket ID',
    'Priority',
    'SLA For first response',
    'SLA For Resolution',
    'Incident Description',
    'Solution Used',
    'Created time',
    'Expected SLA to resolve',
    'Expected SLA to first response',
    'First response time',
    'Resolution time',
    'Close time'
]
df_clean = df_encoded.drop(columns=cols_to_drop, errors='ignore')
print(f"✅ Dropped unused columns. Final shape: {df_clean.shape}")

# ── 8. Handle NaN values ───────────────────────────────────────
df_clean = df_clean.fillna(-1)
print(f"✅ Null values handled. Remaining nulls: {df_clean.isnull().sum().sum()}")

# ── 9. Save cleaned dataset ────────────────────────────────────
os.makedirs('data', exist_ok=True)
df_clean.to_csv('data/cleaned_dataset.csv', index=False)
print("✅ Saved to data/cleaned_dataset.csv")

# ── 10. Final summary ──────────────────────────────────────────
print("\n── Final Dataset Summary ──────────────────────")
print(f"Rows       : {df_clean.shape[0]}")
print(f"Columns    : {df_clean.shape[1]}")
print(f"Target     : priority_label → {df_clean['priority_label'].value_counts().to_dict()}")