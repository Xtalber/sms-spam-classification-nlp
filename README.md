# SMS Spam Classification

NLP pipeline classifying SMS messages as spam or ham using TF-IDF character/word n-grams and Naive Bayes/Linear models.

## Project Architecture

```text
sms-spam-classification-nlp/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** UCI SMS Spam Collection
- **Source:** UCI ML Repository `smsspamcollection.zip` (5,574 real SMS messages)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `5572`
- **N Classes:** `2`
- **Avg Word Count:** `15.6`
- **Class Distribution:** `{'0': 4825, '1': 747}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `LinearSVC`

| Model | accuracy | precision | recall | f1 |
|---|---:|---:|---:|---:|
| MultinomialNB | 0.9677 | 1.0 | 0.7584 | 0.8626 |
| LogisticRegression | 0.9677 | 1.0 | 0.7584 | 0.8626 |
| LinearSVC | 0.9803 | 0.9847 | 0.8658 | 0.9214 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Text Length
![eda_text_length](reports/figures/eda_text_length.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/sms-spam-classification-nlp.git
cd sms-spam-classification-nlp
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Short SMS texts rely heavily on slang, abbreviations, and obfuscated URLs.
- Dataset is predominantly English-language SMS messages.

## Future Improvements

- Add URL/phone-number regex feature extraction alongside TF-IDF.
- Benchmark multilingual transformer embeddings for global SMS filtering.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-22`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
