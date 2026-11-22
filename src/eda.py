"""Exploratory Data Analysis for NLP text classification."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run_eda(df: pd.DataFrame, target_col: str, figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    text_col = [c for c in df.columns if c != target_col][0]
    lengths = df[text_col].astype(str).str.split().str.len()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[target_col].value_counts().sort_index()
    counts.plot(kind="bar", ax=ax, color="#2563eb")
    ax.set_title("Class Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Document Count")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_class_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(lengths.clip(upper=lengths.quantile(0.98)), bins=30, color="#0ea5e9", edgecolor="white")
    ax.set_title("Document Word Count Distribution")
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_text_length.png", dpi=150)
    plt.close(fig)

    return {
        "n_rows": int(df.shape[0]),
        "n_classes": int(df[target_col].nunique()),
        "avg_word_count": round(float(lengths.mean()), 2),
        "class_distribution": {str(k): int(v) for k, v in counts.items()},
    }
