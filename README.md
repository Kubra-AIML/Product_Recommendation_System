# Product Recommendation System (NeuMF + BPR)

A Neural Matrix Factorization (**NeuMF**) product recommendation system trained with **Bayesian Personalized Ranking (BPR)** pairwise loss on a 10-core e-commerce interaction dataset (20,247 users, 11,589 products, 347,393 interactions).

This project packages **Experiment 5 (`Experiment_5_NeuMF_BPR_2to1`)**, the best-performing model from the Colab experimentation notebook, into a modular Python codebase, precomputed inference artifacts, evaluation outputs, and an interactive Streamlit web application.

## Project Structure

```text
Product-Recommendation-System/
│
├── notebooks/
│   └── product_recommendation_neumf.ipynb
│
├── src/
│   ├── model.py        # NeuMF architecture & checkpoint loader
│   ├── train.py        # BPR training & full-catalogue evaluation pipeline
│   └── recommend.py    # Inference wrapper & CLI recommender
│
├── app/
│   └── app.py          # Streamlit interactive recommendation dashboard
│
├── outputs/
│   ├── eda.png         # 10-core dataset exploratory analysis
│   ├── loss.png        # Experiment 5 training/validation BPR loss & NDCG@10
│   ├── results.csv     # Validation & Test metrics vs baselines
│   └── comparison.png  # Model comparison across all experiments
│
├── artifacts/
│   ├── neumf.pt        # Experiment 5 NeuMF checkpoint
│   └── artifacts.pkl   # ID mappings, user history, and item statistics
│
├── requirements.txt
└── README.md
```

## Model Summary (Experiment 5)

- **Architecture**: NeuMF (GMF dim = 32, MLP dim = 32, MLP layers = `(64, 32, 16)`, Dropout = `0.2`)
- **Objective**: Bayesian Personalized Ranking (BPR) loss with 2:1 negative sampling (blocking known train/val/test positives)
- **Optimizer**: Adam (`lr=1e-3`, `weight_decay=1e-6`)
- **Best Validation NDCG@10**: `0.0258` (Epoch 13)

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run CLI recommendations:
   ```bash
   python -m src.recommend --user 0 --top-k 10
   ```

3. Launch the Streamlit app:
   ```bash
   streamlit run app/app.py
   ```
