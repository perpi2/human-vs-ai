# Human vs. AI Text Detection

> **Status:** Work in Progress (Expected completion: December 2026)  
> **Course:** DD1418 Language Engineering, KTH Royal Institute of Technology

## Overview
This project develops and evaluates statistical and machine learning models to distinguish between human-written and AI-generated text. Rather than relying solely on in-domain accuracy, the pipeline is designed to rigorously test **generalization** across unseen language models (*cross-model*) and unseen text domains (*cross-genre*).

## Methodology & Models
To compare classic statistical NLP approaches with modern feature-based classifiers, three model families are implemented and benchmarked on identical, leakage-free data splits:

1. **Bigram Language Model Classifier (`bigram_classifier.py`):** Compares perplexity and log-likelihood scores under human-trained vs. AI-trained bigram models.
2. **Custom Binary Logistic Regression (`logreg_model.py`):** Trained on engineered stylometric features (e.g., lexical diversity, sentence length distribution, punctuation patterns) with feature normalization.
3. **Scikit-Learn Pipeline (`sklearn_models.py`):** Combines TF-IDF vectorization with Logistic Regression, LinearSVC, and Random Forest classifiers.

## Project Structure
```text
human-vs-ai/
├── data/
│   ├── raw/                  # Raw datasets (books/articles + generated AI texts) [gitignored]
│   └── processed/            # Cleaned CSV/JSONL splits: train, val, test_indomain, test_crossmodel, test_crossgenre
├── src/
│   ├── data_prep.py          # Text cleaning, chunking, and leakage-free splitting
│   ├── features.py           # Stylometric feature extraction and normalization
│   ├── bigram_classifier.py  # Model 1: Bigram language model classifier
│   ├── logreg_model.py       # Model 2: Custom Binary Logistic Regression on stylometric features
│   ├── sklearn_models.py     # Model 3: TF-IDF + LogisticRegression / LinearSVC / RandomForest
│   ├── train.py              # Training script; saves trained models and scalers to saved_models/
│   └── evaluate.py           # Runs all evaluation suites and exports metrics/plots
├── saved_models/             # Serialized model weights, language models, and scalers (.pkl/.txt) [gitignored]
├── app.py                    # Interactive demo (CLI / Streamlit)
└── README.md                 # Project documentation and usage instructions
```

## Evaluation Setup & Benchmarks
Models are evaluated using **Accuracy**, **F1-score**, and **ROC-AUC** across three distinct test suites:

| Model | In-Domain (F1) | Cross-Model (F1) | Cross-Genre (F1) |
| :--- | :---: | :---: | :---: |
| Bigram Classifier | *TBD* | *TBD* | *TBD* |
| Stylometric Logistic Regression | *TBD* | *TBD* | *TBD* |
| TF-IDF + Logistic Regression | *TBD* | *TBD* | *TBD* |
| TF-IDF + LinearSVC | *TBD* | *TBD* | *TBD* |
| TF-IDF + Random Forest | *TBD* | *TBD* | *TBD* |

*(Benchmark results will be populated upon completion of the final evaluation run.)*

## Getting Started

### Prerequisites
- Python 3.10+
- Recommended: virtual environment (`venv` or `conda`)

### Installation
```bash
git clone https://github.com/perpi2/human-vs-ai.git
cd human-vs-ai
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Usage
1. **Prepare data:** Place raw text corpora in `data/raw/` and run:
   ```bash
   python src/data_prep.py
   ```
2. **Train models:**
   ```bash
   python src/train.py
   ```
3. **Evaluate across all test suites:**
   ```bash
   python src/evaluate.py
   ```
4. **Run interactive demo:**
   ```bash
   python app.py
   ```

## Author
**Per Pettersson Ihse** – M.Sc. Student in Industrial Engineering and Management (Applied Mathematics), KTH Royal Institute of Technology.
