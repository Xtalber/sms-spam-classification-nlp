"""Model training and evaluation for NLP text classification."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def train_and_evaluate(X_train, X_test, y_train, y_test, vectorizer, models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    candidates = {
        "MultinomialNB": MultinomialNB(),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "LinearSVC": LinearSVC(random_state=42),
    }
    avg = "binary" if len(np.unique(y_train)) == 2 else "weighted"
    results = {}
    best_name = None
    best_f1 = -1.0
    best_pipe = None
    best_preds = None

    for name, est in candidates.items():
        pipe = Pipeline([("tfidf", vectorizer), ("model", est)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        f1 = float(f1_score(y_test, preds, average=avg, zero_division=0))
        results[name] = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(precision_score(y_test, preds, average=avg, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds, average=avg, zero_division=0)), 4),
            "f1": round(f1, 4),
        }
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipe = pipe
            best_preds = preds

    joblib.dump(best_pipe, models_dir / "best_model.joblib")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    ax.bar(names, [results[n]["f1"] for n in names], color=["#64748b", "#0ea5e9", "#2563eb"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 Score")
    ax.set_title("NLP Model Comparison (Test F1)")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(y_test, best_preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix ({best_name})")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    return {"best_model": best_name, "models": results}
