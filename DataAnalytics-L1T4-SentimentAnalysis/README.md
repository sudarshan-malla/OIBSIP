# Task 4: Sentiment Analysis

## Objective
Build a machine learning pipeline that classifies customer feedback into **positive**, **negative**, or **neutral** sentiment using NLP preprocessing, TF-IDF vectorization, and supervised classification models.

## Files Included
* `sentiment_analysis.py` — End-to-end NLP preprocessing, TF-IDF feature extraction, Multinomial Naive Bayes & Logistic Regression training, error analysis, and chart generation.
* `sentiment_analysis.ipynb` — Interactive Jupyter Notebook running the sentiment analysis workflow with explanations.
* `customer_reviews.csv` — Input review dataset (automatically generated with balanced positive, negative, and neutral samples if you do not supply your own CSV).
* `outputs/` — Generated sentiment distribution plot, top keywords per sentiment chart, confusion matrices, and model comparison CSV[cite: 3, 33].

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python sentiment_analysis.py
