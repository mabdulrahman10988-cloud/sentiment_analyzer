"""
Movie Review Sentiment Analyzer
================================
Classifies movie reviews as positive or negative using Logistic Regression
with TF-IDF vectorization.

Dependencies: scikit-learn, pandas, numpy
Install: pip install scikit-learn pandas numpy

Run: python sentiment_analyzer.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                              roc_auc_score)
from sklearn.pipeline import Pipeline
import joblib

# ── 1. Dataset ────────────────────────────────────────────────────────────────
# To use the full IMDB dataset, download it from:
# https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
# and save as imdb.csv (columns: review, sentiment)
#
# A built-in demo dataset is included below.

DEMO_REVIEWS = [
    ("An absolute masterpiece. The storytelling is brilliant and the acting superb.", "positive"),
    ("I was completely blown away by this film. Highly recommend to everyone.", "positive"),
    ("Wonderful cinematography and a touching story that will stay with you.", "positive"),
    ("This is one of the best films I have ever watched. Pure cinema.", "positive"),
    ("The performances were outstanding and the plot was incredibly engaging.", "positive"),
    ("A beautiful film with great depth and emotional resonance.", "positive"),
    ("Brilliantly directed with a stunning visual style and compelling characters.", "positive"),
    ("An entertaining and fun movie that keeps you hooked till the end.", "positive"),
    ("The script is intelligent and the direction is top-notch.", "positive"),
    ("I loved every minute of it. A rare gem in modern cinema.", "positive"),
    ("Fantastic acting and a gripping story. Could not stop watching.", "positive"),
    ("Heartwarming and funny with an excellent cast performance.", "positive"),
    ("This was a genuinely moving experience that left me speechless.", "positive"),
    ("A compelling drama with nuanced performances and sharp writing.", "positive"),
    ("The movie exceeded all my expectations. A true work of art.", "positive"),
    ("Terrible film. The plot made no sense and the acting was awful.", "negative"),
    ("A complete waste of time. Boring from start to finish.", "negative"),
    ("One of the worst movies I have ever seen. Poorly made.", "negative"),
    ("The story was predictable and the dialogue was painful to listen to.", "negative"),
    ("Absolutely dreadful. Save yourself the time and skip this one.", "negative"),
    ("The characters were flat and the plot went nowhere.", "negative"),
    ("Disappointing on every level. The direction was confused and lazy.", "negative"),
    ("Honestly just bad. No redeeming qualities whatsoever.", "negative"),
    ("The script felt rushed and the acting was unconvincing.", "negative"),
    ("A mess of a film with no clear direction or purpose.", "negative"),
    ("I fell asleep halfway through. Nothing interesting happens.", "negative"),
    ("Poorly edited with a storyline that collapses halfway through.", "negative"),
    ("The worst movie of the year. Avoid at all costs.", "negative"),
    ("Shallow and uninspired. Not worth your time or money.", "negative"),
    ("Badly written and terribly acted. A huge disappointment.", "negative"),
]


def load_or_generate_data():
    try:
        df = pd.read_csv('imdb.csv', encoding='utf-8')
        df.columns = df.columns.str.lower()
        df = df.rename(columns={'review': 'review', 'sentiment': 'label'})
        print(f"Loaded {len(df)} real samples from imdb.csv")
    except FileNotFoundError:
        print("imdb.csv not found — using built-in demo data.")
        reviews, labels = zip(*DEMO_REVIEWS)
        df = pd.DataFrame({'review': reviews, 'label': labels})
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ── 2. Preprocessing ──────────────────────────────────────────────────────────

def preprocess(df):
    df = df.dropna(subset=['review', 'label'])
    df['label_num'] = (df['label'].str.lower() == 'positive').astype(int)
    return df


# ── 3. Train & Evaluate ───────────────────────────────────────────────────────

def train_model(df):
    X = df['review']
    y = df['label_num']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            stop_words='english',
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ('clf', LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=42
        )),
    ])

    pipeline.fit(X_train, y_train)
    y_pred      = pipeline.predict(X_test)
    y_pred_prob = pipeline.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 55)
    print("       SENTIMENT ANALYZER — RESULTS")
    print("=" * 55)
    print(f"Accuracy:   {accuracy_score(y_test, y_pred) * 100:.1f}%")
    print(f"ROC-AUC:    {roc_auc_score(y_test, y_pred_prob):.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=['Negative', 'Positive']))

    # Cross-validation
    cv_scores = cross_val_score(pipeline, X, y, cv=3, scoring='accuracy')
    print(f"Cross-val (3-fold): {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")
    print("=" * 55)

    return pipeline


# ── 4. Feature Importance ─────────────────────────────────────────────────────

def show_top_features(model, n=10):
    vectorizer = model.named_steps['tfidf']
    clf        = model.named_steps['clf']
    feature_names = np.array(vectorizer.get_feature_names_out())
    coef = clf.coef_[0]

    top_pos = feature_names[np.argsort(coef)[-n:]][::-1]
    top_neg = feature_names[np.argsort(coef)[:n]]

    print("\nTop words indicating POSITIVE sentiment:")
    print("  " + ", ".join(top_pos))
    print("\nTop words indicating NEGATIVE sentiment:")
    print("  " + ", ".join(top_neg))


# ── 5. Interactive CLI ────────────────────────────────────────────────────────

def predict_interactive(model):
    print("\n--- Interactive Prediction (type 'quit' to exit) ---")
    while True:
        review = input("\nEnter a movie review: ").strip()
        if review.lower() == 'quit':
            break
        if not review:
            continue
        pred = model.predict([review])[0]
        prob = model.predict_proba([review])[0]
        label = "POSITIVE" if pred == 1 else "NEGATIVE"
        conf  = max(prob) * 100
        print(f"Sentiment: {label} ({conf:.0f}% confidence)")


# ── 6. Batch Predict ─────────────────────────────────────────────────────────

def predict_batch(model, reviews):
    preds = model.predict(reviews)
    probs = model.predict_proba(reviews)
    print("\n--- Batch Predictions ---")
    for review, pred, prob in zip(reviews, preds, probs):
        label = "POSITIVE" if pred == 1 else "NEGATIVE"
        conf  = max(prob) * 100
        print(f"[{label}] ({conf:.0f}%): {review[:65]}")


# ── 7. Save Model ─────────────────────────────────────────────────────────────

def save_model(model, path="sentiment_model.pkl"):
    joblib.dump(model, path)
    print(f"\nModel saved to {path}")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df    = load_or_generate_data()
    df    = preprocess(df)
    model = train_model(df)
    show_top_features(model)

    sample_reviews = [
        "This movie was an absolute delight, beautifully crafted.",
        "One of the most boring films I have sat through. Painful.",
        "Incredible performances and a story that genuinely moved me.",
        "The plot made no sense and the ending was a huge letdown.",
    ]
    predict_batch(model, sample_reviews)
    save_model(model)

    # Uncomment to run interactive mode:
    # predict_interactive(model)
