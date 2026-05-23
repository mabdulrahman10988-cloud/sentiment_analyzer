# Movie Review Sentiment Analyzer

A Natural Language Processing model that classifies movie reviews as positive or negative.

## Tech Stack
- Python 3.x
- Pandas, Numpy
- Scikit-learn (TF-IDF + Logistic Regression)
- Joblib (model persistence)

## How It Works
1. Reviews are preprocessed and vectorized using TF-IDF with bigram support
2. Logistic Regression with L2 regularization is trained on labeled reviews
3. Model is evaluated with accuracy, ROC-AUC, and 3-fold cross-validation

## Setup
```bash
pip install -r requirements.txt
python sentiment_analyzer.py
```

## Using the Full IMDB Dataset
Download the [IMDB 50K Reviews Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
and place it as `imdb.csv` in the project folder. The script will auto-detect it.

## Skills Demonstrated
- Text preprocessing and feature engineering (TF-IDF, n-grams)
- Logistic Regression for binary classification
- Cross-validation and model evaluation (accuracy, ROC-AUC)
- Feature importance analysis (top contributing words)
- ML pipeline construction with Scikit-learn
- Model export/import with joblib
- Interactive CLI prediction interface
