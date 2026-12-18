# Product Recommendation System (NeuMF + BPR)

A Neural Matrix Factorization (**NeuMF**) product recommendation system trained with **Bayesian Personalized Ranking (BPR)** pairwise loss on the Amazon Electronics 10-core dataset (`20,247` users, `11,589` products, `347,393` interactions).

This repository packages **Experiment 5 (`Experiment_5_NeuMF_BPR_2to1`)**, the best-performing model from `10_crore_dataset_PRS.ipynb`, together with its original Amazon user/ASIN mappings, product metadata, evaluation outputs, and a 5-page modular Streamlit demo application.

## Project Structure

```text
Product-Recommendation-System/
│
├── .streamlit/
│   └── config.toml                 # Light theme configuration
│
├── notebooks/
│   └── product_recommendation_neumf.ipynb
│
├── src/
│   ├── model.py                    # NeuMF architecture & checkpoint loader
│   ├── train.py                    # BPR training & full-catalogue evaluation
│   └── recommend.py                # CLI recommender
│
├── app/
│   ├── app.py                      # Streamlit entrypoint & 5-page sidebar navigation
│   ├── data_loader.py              # Cached loaders for artifacts, mappings, metadata, results
│   ├── recommender.py              # Amazon Customer ID -> NeuMF/Popularity + ASIN metadata
│   └── app_pages/
│       ├── home.py                 # Page 1: Home / Dashboard
│       ├── product_recommendation.py   # Page 2: Product Recommendation
│       ├── recommendation_results.py   # Page 3: Recommendation Results
│       ├── dataset_overview.py         # Page 4: Dataset Overview
│       └── model_evaluation.py         # Page 5: Model Evaluation
│
├── outputs/
│   ├── eda.png                     # 6-panel exploratory data analysis
│   ├── loss.png                    # Experiment 5 training/validation BPR loss
│   ├── results.csv                 # Final test metrics (20,247 test users)
│   ├── experiment5_loss_history.csv
│   └── comparison.png              # Test comparison at K=5 and K=10
│
├── artifacts/
│   ├── neumf.pt                    # Experiment 5 NeuMF checkpoint
│   ├── artifacts.pkl               # 10-core IDs, history, popularity, dataset stats
│   ├── mappings.pkl                # Original Amazon user ID & ASIN mappings
│   └── product_metadata.pkl        # 10-core product titles, brands, prices, image URLs
│
├── requirements.txt
└── README.md
```

## Final Test Results (20,247 Test Users)

| Metric | Popularity | Average Rating | NeuMF (Experiment 5) |
| --- | --- | --- | --- |
| `precision@5` | 0.0087 | 0.0004 | **0.0091** |
| `recall@5` | 0.0165 | 0.0007 | **0.0174** |
| `ndcg@5` | **0.0153** | 0.0007 | 0.0152 |
| `precision@10` | 0.0064 | 0.0003 | **0.0073** |
| `recall@10` | 0.0241 | 0.0009 | **0.0279** |
| `ndcg@10` | 0.0183 | 0.0007 | **0.0193** |

## Running Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Launch the Streamlit demo application:
   ```bash
   python -m streamlit run app/app.py
   ```

3. (Optional) Run CLI recommendations:
   ```bash
   python -m src.recommend --user 0 --top-k 10
   ```
