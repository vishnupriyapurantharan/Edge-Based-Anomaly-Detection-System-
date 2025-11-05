#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Isolation Forest Training Pipeline v3.4 (PRODUCTION READY) + REPORT PLOTS

Produces training artifacts (model .pkl & predictions csv) and a 12-panel
diagnostic report image training_report_v3.4.png that matches the layout
you provided (score distribution, confusion matrix, ROC, per-sensor plots, etc).

Author: Vishnu Priya P
Date: November 2025
"""

import os
import joblib
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import gridspec

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)

warnings.filterwarnings("ignore")
# Use a compatible whitegrid style across Matplotlib versions
try:
    plt.style.use('seaborn-v0_8-whitegrid')  # Matplotlib 3.6+
except OSError:
    try:
        plt.style.use('seaborn-whitegrid')  # Older Matplotlib
    except OSError:
        plt.style.use('ggplot')  # Fallback

# ---------------- CONFIG ----------------
CONFIG = {
    'data': {
        'csv_path': 'sensor_data_improved_rebalanced.csv',
        'test_size': 0.20,
        'random_state': 42
    },
    'model': {
        'n_estimators': 200,
        'max_samples': 256,
        'contamination': 0.05,
        'max_features': 0.8,
        'random_state': 42
    },
    'output': {
        'model_file': 'isolation_forest_improved_v3.4_production.pkl',
        'csv_file': 'improved_predictions_with_scores_v3.4.csv',
        'report_png': 'training_report_v3.4.png'
    }
}

SENSOR_RANGES = {
    'LDR':         {'normal': (235, 245), 'anomaly': '<235'},
    'Force':       {'normal': (233, 235), 'anomaly': '<233 or >235'},
    'Gas':         {'normal': (40, 70),   'anomaly': '>=80'},
    'Temperature': {'normal': (22, 32),   'anomaly': '<18 or >33'},
    'Humidity':    {'normal': (50, 85),   'anomaly': '<35 or >=90'}
}

FEATURE_COLUMNS = [
    'LDR', 'Force', 'Gas', 'Temperature', 'Humidity',
    'LDR_Force_Ratio', 'Gas_Temp_Interaction',
    'Humidity_Temp_Diff', 'Sensor_Variance', 'Sensor_Range'
]

# ---------------- helpers ----------------
def line(style="─", n=90): print(style * n)
def heading(step_title):
    print()
    line("─", 90)
    print(step_title)
    line("─", 90)
    print()

# ---------------- feature engineering ----------------
def engineer_features(df):
    # coerce to numeric where appropriate
    for c in ['LDR', 'Force', 'Gas', 'Temperature', 'Humidity']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['LDR_Force_Ratio'] = df['LDR'] / (df['Force'] + 1e-6)
    df['Gas_Temp_Interaction'] = df['Gas'] * df['Temperature']
    df['Humidity_Temp_Diff'] = (df['Humidity'] - df['Temperature']).abs()
    df['Sensor_Variance'] = df[['LDR', 'Force', 'Gas', 'Temperature', 'Humidity']].std(axis=1)
    df['Sensor_Range'] = df[['LDR', 'Force', 'Gas', 'Temperature', 'Humidity']].max(axis=1) - \
                         df[['LDR', 'Force', 'Gas', 'Temperature', 'Humidity']].min(axis=1)
    return df

# ---------------- data load & preprocess (no leakage) ----------------
def load_and_preprocess():
    heading("STEP 1: DATA LOADING & PREPROCESSING (LEAKAGE-FREE)")
    csv_path = CONFIG['data']['csv_path']
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['LDR', 'Force', 'Gas', 'Temperature', 'Humidity', 'label'])
    print(f"✓ Dataset loaded: {len(df)} samples, {len(df.columns)} columns")

    df = engineer_features(df)
    if 'label' not in df.columns:
        raise KeyError("CSV must contain a 'label' column with 0 (normal) / 1 (anomaly) values")

    y = df['label'].astype(int).values
    X = df[FEATURE_COLUMNS].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=CONFIG['data']['test_size'], stratify=y,
        random_state=CONFIG['data']['random_state']
    )

    print("\nFitting StandardScaler on TRAIN only (no leakage)...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)
    print("✓ Preprocessing complete (10 total features)")
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set:     {len(X_test)} samples")
    return X_train, X_test, y_train, y_test, scaler, df

# ---------------- model training ----------------
def train_model(X_train):
    heading("STEP 2: ISOLATION FOREST TRAINING (IMPROVED PARAMETERS)")
    params = CONFIG['model']
    model = IsolationForest(**params)
    model.fit(X_train)
    print("✓ Model training complete")
    return model

# ---------------- evaluation & threshold calibration ----------------
def evaluate_model(model, X_test, y_test):
    heading("STEP 3: MODEL EVALUATION & THRESHOLD CALIBRATION")
    anomaly_scores = -model.score_samples(X_test)
    thresholds = np.linspace(0.30, 0.60, 7)

    print(f"{'Threshold':<12}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}")
    line("─", 65)
    results = []
    for t in thresholds:
        preds = (anomaly_scores >= t).astype(int)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        print(f"{t:<12.2f}{acc:<12.4f}{prec:<12.4f}{rec:<12.4f}{f1:<12.4f}")
        results.append((t, acc, prec, rec, f1))

    # pick best by F1, tie-breaker -> recall
    best = max(results, key=lambda x: (x[4], x[3]))
    best_t, acc, prec, rec, f1 = best
    preds_final = (anomaly_scores >= best_t).astype(int)
    cm = confusion_matrix(y_test, preds_final)
    roc = roc_auc_score(y_test, preds_final)
    print(f"\n✓ Best Threshold (Balanced F1): {best_t:.2f}")
    print(f"  Accuracy={acc:.3f}, Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}, ROC-AUC={roc:.3f}")
    print("\nConfusion Matrix:\n", cm)
    print("\nDetailed Report:\n", classification_report(y_test, preds_final, digits=4))
    calibration = {'best_threshold': float(best_t), 'accuracy': float(acc),
                   'precision': float(prec), 'recall': float(rec), 'f1': float(f1), 'roc_auc': float(roc)}
    return preds_final, anomaly_scores, calibration

# ---------------- plotting/report generation ----------------
def generate_report_png(df_full, model, scaler, calibration, out_png):
    """
    Generates a multi-panel diagnostic figure and saves to out_png.
    df_full must contain original columns: LDR, Force, Gas, Temperature, Humidity, label
    """
    print("\nGenerating diagnostic report image...")
    X_all = df_full[FEATURE_COLUMNS].values
    Xs_all = scaler.transform(X_all)
    scores_all = -model.score_samples(Xs_all)
    best_t = calibration['best_threshold']
    preds_all = (scores_all >= best_t).astype(int)

    # Derived arrays
    y_true = df_full['label'].astype(int).values
    idx = np.arange(len(df_full))

    # Confusion matrix on full data vs predicted using the best threshold
    cm = confusion_matrix(y_true, preds_all)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)

    # Performance metrics on full data
    acc = accuracy_score(y_true, preds_all)
    prec = precision_score(y_true, preds_all, zero_division=0)
    rec = recall_score(y_true, preds_all, zero_division=0)
    f1 = f1_score(y_true, preds_all, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # Feature correlations with label (simple importance proxy)
    corr_vals = []
    for feat in ['LDR', 'Force', 'Gas', 'Temperature', 'Humidity']:
        corr = np.corrcoef(df_full[feat].astype(float), y_true)[0,1]
        corr_vals.append(abs(corr))

    # Setup figure grid (4 rows x 3 cols = 12 plots)
    fig = plt.figure(figsize=(20, 24))
    gs = gridspec.GridSpec(4, 3, height_ratios=[1, 1, 1, 1.1], hspace=0.4, wspace=0.35)

    # 1) Distribution of anomaly scores (by true label)
    ax0 = fig.add_subplot(gs[0, 0])
    bins = 60
    ax0.hist(scores_all[y_true == 0], bins=bins, alpha=0.8, label='Normal', color='#2ecc71')
    ax0.hist(scores_all[y_true == 1], bins=bins, alpha=0.9, label='Anomaly', color='#e74c3c')
    ax0.set_title('Distribution of Anomaly Scores')
    ax0.set_xlabel('Anomaly Score')
    ax0.set_ylabel('Frequency')
    ax0.legend()

    # 2) Confusion matrix
    ax1 = fig.add_subplot(gs[0, 1])
    im = ax1.imshow(cm, cmap='RdYlGn_r', aspect='auto')
    ax1.set_xticks([0,1]); ax1.set_xticklabels(['Normal','Anomaly'])
    ax1.set_yticks([0,1]); ax1.set_yticklabels(['Normal','Anomaly'])
    ax1.set_title('Confusion Matrix')
    for (i, j), val in np.ndenumerate(cm):
        ax1.text(j, i, str(val), ha='center', va='center', fontsize=14, color='black')
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.02)

    # 3) Performance metrics horizontal bar
    ax2 = fig.add_subplot(gs[0, 2])
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity']
    values = [acc, prec, rec, f1, specificity]
    y_pos = np.arange(len(metrics))
    ax2.barh(y_pos, values, color=['#3498db','#9b59b6','#e67e22','#2ecc71','#34495e'])
    ax2.set_yticks(y_pos); ax2.set_yticklabels(metrics)
    ax2.set_xlim(0,1.05)
    for i, v in enumerate(values):
        ax2.text(v + 0.01, i, f"{v:.3f}", va='center')
    ax2.set_title('Performance Metrics')

    # 4) LDR scatter with TP markers
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.scatter(idx[y_true==0], df_full.loc[y_true==0,'LDR'], s=10, alpha=0.6, label='True Negative', color='#2ecc71')
    tp_mask = (y_true==1) & (preds_all==1)
    ax3.scatter(idx[tp_mask], df_full.loc[tp_mask,'LDR'], s=50, marker='X', color='#e74c3c', label='True Positive')
    ax3.set_title('LDR Sensor Readings')
    ax3.set_xlabel('Sample Index'); ax3.set_ylabel('LDR Value')
    ax3.legend()

    # 5) Force scatter
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.scatter(idx[y_true==0], df_full.loc[y_true==0,'Force'], s=10, alpha=0.6, color='#2ecc71', label='True Negative')
    ax4.scatter(idx[tp_mask], df_full.loc[tp_mask,'Force'], s=50, marker='X', color='#e74c3c', label='True Positive')
    ax4.set_title('Force Sensor Readings')
    ax4.set_xlabel('Sample Index'); ax4.set_ylabel('Force Value')
    ax4.legend()

    # 6) Gas scatter
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.scatter(idx[y_true==0], df_full.loc[y_true==0,'Gas'], s=10, alpha=0.6, color='#2ecc71', label='True Negative')
    ax5.scatter(idx[tp_mask], df_full.loc[tp_mask,'Gas'], s=50, marker='X', color='#e74c3c', label='True Positive')
    ax5.set_title('Gas Sensor Readings')
    ax5.set_xlabel('Sample Index'); ax5.set_ylabel('Gas Value')
    ax5.legend()

    # 7) Temperature scatter
    ax6 = fig.add_subplot(gs[2, 0])
    ax6.scatter(idx[y_true==0], df_full.loc[y_true==0,'Temperature'], s=10, alpha=0.6, color='#2ecc71', label='True Negative')
    ax6.scatter(idx[tp_mask], df_full.loc[tp_mask,'Temperature'], s=50, marker='X', color='#e74c3c', label='True Positive')
    ax6.set_title('Temperature Sensor Readings')
    ax6.set_xlabel('Sample Index'); ax6.set_ylabel('Temperature (°C)')
    ax6.legend()

    # 8) Humidity scatter
    ax7 = fig.add_subplot(gs[2, 1])
    ax7.scatter(idx[y_true==0], df_full.loc[y_true==0,'Humidity'], s=10, alpha=0.6, color='#2ecc71', label='True Negative')
    ax7.scatter(idx[tp_mask], df_full.loc[tp_mask,'Humidity'], s=50, marker='X', color='#e74c3c', label='True Positive')
    ax7.set_title('Humidity Sensor Readings')
    ax7.set_xlabel('Sample Index'); ax7.set_ylabel('Humidity (%)')
    ax7.legend()

    # 9) ROC Curve (computed using scores_all vs y_true)
    ax8 = fig.add_subplot(gs[2, 2])
    fpr, tpr, _ = roc_curve(y_true, scores_all)
    auc_val = roc_auc_score(y_true, scores_all)
    ax8.plot(fpr, tpr, color='#e74c3c', lw=2, label=f'ROC (AUC = {auc_val:.3f})')
    ax8.plot([0,1],[0,1], 'k--', lw=1)
    ax8.set_xlim(0,1); ax8.set_ylim(0,1)
    ax8.set_xlabel('False Positive Rate'); ax8.set_ylabel('True Positive Rate'); ax8.set_title('ROC Curve')
    ax8.legend(loc='lower right')

    # 10) Boxplot anomaly score by true label
    ax9 = fig.add_subplot(gs[3, 0])
    data_box = [scores_all[y_true==0], scores_all[y_true==1]]
    ax9.boxplot(data_box, labels=['Normal','Anomaly'], patch_artist=True,
                boxprops=dict(facecolor='#2ecc71', color='black'))
    ax9.set_title('Anomaly Score by True Label'); ax9.set_ylabel('Anomaly Score')

    # 11) Prediction distribution bar (TN, FP, FN, TP)
    ax10 = fig.add_subplot(gs[3, 1])
    counts = {'True Negative': int(tn), 'False Positive': int(fp), 'False Negative': int(fn), 'True Positive': int(tp)}
    labels = list(counts.keys()); values = list(counts.values())
    colors = ['#2ecc71','#f39c12','#f1c40f','#e74c3c']
    ax10.bar(labels, values, color=colors)
    for i, v in enumerate(values):
        ax10.text(i, v + max(values)*0.01, str(v), ha='center')
    ax10.set_title('Prediction Distribution')

    # 12) Feature importance proxy (abs correlation with label)
    ax11 = fig.add_subplot(gs[3, 2])
    feats = ['LDR','Force','Gas','Temperature','Humidity']
    ax11.barh(feats, corr_vals, color='#3498db')
    for i, v in enumerate(corr_vals):
        ax11.text(v + 0.002, i, f"{v:.3f}", va='center')
    ax11.set_xlim(0, max(corr_vals)*1.15 if max(corr_vals) > 0 else 0.1)
    ax11.set_title('Feature Importance (abs corr with label)')

    # overall title
    fig.suptitle('Isolation Forest Anomaly Detection - Calibrated for Your Sensors', fontsize=18, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"✓ Report saved to: {out_png}")

# ---------------- export ----------------
def export_model(model, scaler, preds, scores, calibration, sensor_ranges):
    heading("STEP 4: MODEL EXPORT (PRODUCTION)")
    package = {
        'model': model,
        'scaler': scaler,
        'feature_names': FEATURE_COLUMNS,
        'calibration': calibration,
        'sensor_ranges': sensor_ranges,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    out_file = CONFIG['output']['model_file']
    joblib.dump(package, out_file, compress=3)
    print(f"✓ Model + calibration exported: {out_file}")

    df_out = pd.DataFrame({'prediction': preds, 'anomaly_score': scores})
    csv_out = CONFIG['output']['csv_file']
    df_out.to_csv(csv_out, index=False)
    print(f"✓ Predictions saved to: {csv_out}")

# ---------------- main ----------------
def main():
    print(f"Starting Isolation Forest Training v3.4...\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    X_train, X_test, y_train, y_test, scaler, df_full = load_and_preprocess()
    model = train_model(X_train)
    preds, scores, calibration = evaluate_model(model, X_test, y_test)

    # For reporting, compute scores/predictions on the full dataset (scale with the same scaler)
    X_all = df_full[FEATURE_COLUMNS].values
    Xs_all = scaler.transform(X_all)
    scores_all = -model.score_samples(Xs_all)
    preds_all = (scores_all >= calibration['best_threshold']).astype(int)

    export_model(model, scaler, preds_all, scores_all, calibration, SENSOR_RANGES)
    generate_report_png(df_full, model, scaler, calibration, CONFIG['output']['report_png'])

    print()
    line("═", 90)
    print("✓ TRAINING PIPELINE COMPLETED SUCCESSFULLY (v3.4)")
    line("═", 90)
    print("\nSaved Artifacts:")
    print(f"  • {CONFIG['output']['model_file']}")
    print(f"  • {CONFIG['output']['csv_file']}")
    print(f"  • {CONFIG['output']['report_png']}")
    print("\nCalibration Summary:")
    for k, v in calibration.items():
        print(f"  {k:<15}: {v}")
    print("\nSensor Ranges exported with model (for backend use):")
    for s, r in SENSOR_RANGES.items():
        print(f"  {s:12s}: normal={r['normal']}, anomaly={r['anomaly']}")

if __name__ == "__main__":
    main()
