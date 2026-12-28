#!/usr/bin/env python3
"""Train NSL alphabet landmark classifiers; write metrics + SVG figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib
from src.features import CONNECTIONS, featurise

ROOT = Path(__file__).parent
SEED = 42

def main():
    df = pd.read_csv(ROOT / "data" / "hand_landmark_data.csv")
    labels = sorted(df["label"].unique())
    X = featurise(df.drop(columns=["label"]).to_numpy())
    y = df["label"].to_numpy()
    # Stratified 70/15/15. No signer IDs in the dataset, so signer-aware
    # splitting is impossible; see README limitations.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.15, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.15/0.85, stratify=y_tr, random_state=SEED)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=SEED),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    results, fitted = {}, {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        va, te = model.predict(X_va), model.predict(X_te)
        results[name] = {
            "val_accuracy": round(float(accuracy_score(y_va, va)), 4),
            "val_macro_f1": round(float(f1_score(y_va, va, average="macro")), 4),
            "test_accuracy": round(float(accuracy_score(y_te, te)), 4),
            "test_macro_f1": round(float(f1_score(y_te, te, average="macro")), 4),
        }
        fitted[name] = (model, te)
        print(name, results[name])
    best_name = max(results, key=lambda n: results[n]["val_macro_f1"])
    best, y_pred = fitted[best_name]
    report = classification_report(y_te, y_pred, labels=labels, output_dict=True, zero_division=0)
    metrics = {"dataset_rows": int(len(df)), "classes": labels,
               "split": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
               "models": results, "best_model_by_val_macro_f1": best_name,
               "best_test_per_class": {c: {k: round(float(report[c][k]), 4)
                                           for k in ("precision", "recall", "f1-score", "support")}
                                       for c in labels}}
    (ROOT / "results").mkdir(exist_ok=True); (ROOT / "figures").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": best, "labels": labels}, ROOT / "results" / "best_model.joblib")

    # Figures (SVG for GitHub)
    cm = confusion_matrix(y_te, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues"); ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {best_name} (test, n={len(y_te)})")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "confusion_matrix.svg"); plt.close(fig)

    f1s = [report[c]["f1-score"] for c in labels]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(labels, f1s, color="#2563eb"); ax.set_ylim(0, 1.05); ax.set_ylabel("F1")
    ax.set_title(f"Per-class F1 — {best_name} (test)"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "per_class_f1.svg"); plt.close(fig)

    counts = df["label"].value_counts().reindex(labels)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(labels, counts, color="#0e7490"); ax.set_ylabel("Samples")
    ax.set_title("Class balance (full dataset)"); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "class_balance.svg"); plt.close(fig)

    # Example landmark skeletons, one per a few classes
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, cls in zip(axes.ravel(), ["A", "B", "C", "L", "V", "W", "Y", "_"]):
        row = df[df.label == cls].iloc[0, 1:].to_numpy(float).reshape(21, 3)
        for a, b in CONNECTIONS:
            ax.plot([row[a,0], row[b,0]], [-row[a,1], -row[b,1]], "o-", ms=3, lw=1)
        ax.set_title(f"Class {cls}"); ax.set_aspect("equal"); ax.axis("off")
    fig.suptitle("Example hand landmarks (21 points, wrist-centred)")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "landmark_examples.svg"); plt.close(fig)
    print("Best:", best_name, results[best_name])

if __name__ == "__main__":
    main()
