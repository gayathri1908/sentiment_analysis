# ============================================================
# PROJECT 2: Sentiment Analysis on Customer Reviews
# Amazon ML Summer School - Resume Project
# ============================================================
# SETUP: pip install pandas numpy scikit-learn matplotlib seaborn nltk
# RUN:   python project2_sentiment_analysis.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import warnings
warnings.filterwarnings('ignore')

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.pipeline import Pipeline

# Download NLTK data
for pkg in ['stopwords', 'punkt', 'wordnet']:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

print("=" * 60)
print("   SENTIMENT ANALYSIS ON CUSTOMER REVIEWS")
print("   TF-IDF + Logistic Regression / Naive Bayes / SVM")
print("=" * 60)

# ── 1. CREATE SYNTHETIC AMAZON REVIEW DATASET ─────────────────
np.random.seed(42)

positive_reviews = [
    "This product is absolutely amazing and exceeded all my expectations",
    "Excellent quality, fast shipping, highly recommend to everyone",
    "Best purchase I have made this year, works perfectly",
    "Outstanding product, great value for money, very satisfied",
    "Incredible build quality, arrived on time, love it",
    "Five stars, this is exactly what I was looking for",
    "Perfect product, great customer service, will buy again",
    "Superb quality and fast delivery, very happy with purchase",
    "Highly recommend this product, works great and looks amazing",
    "Fantastic item, well packaged and delivered quickly",
    "Great product at an affordable price, very impressed",
    "Exceeded my expectations, very high quality and durable",
    "Wonderful product, does exactly what it promises",
    "Amazing value, premium feel, very satisfied customer",
    "Brilliant product, well made, shipped quickly, love it",
]

negative_reviews = [
    "Terrible product, broke after two days, complete waste of money",
    "Very disappointed, nothing like the description, poor quality",
    "Worst purchase ever, stopped working immediately, avoid this",
    "Horrible quality, cheap materials, fell apart right away",
    "Do not buy this, it is a scam, total waste of money",
    "Poor quality control, arrived damaged, very unhappy",
    "Extremely disappointed, does not work as advertised at all",
    "Terrible experience, customer service was unhelpful and rude",
    "Cheap and nasty product, broke on first use, very frustrating",
    "Absolutely awful, nothing worked and support ignored me",
    "Disgusting quality, broke within a week, totally useless",
    "Stay away from this product, it is a complete disappointment",
    "Waste of money, product stopped working after one day",
    "Very bad quality, not worth the price at all, regret buying",
    "Horrible product, misleading photos, do not recommend",
]

neutral_reviews = [
    "Product is okay, does what it says, nothing special",
    "Average quality, arrived on time, meets basic expectations",
    "It works fine, not the best but not the worst either",
    "Decent product for the price, has some minor issues",
    "Okay purchase, took a while to arrive but works alright",
    "Not bad not great, does the job well enough I suppose",
    "Reasonable quality, packaging could be better though",
    "Satisfactory product, delivery was on time as expected",
    "Average item, works as expected, nothing to complain about",
    "It is fine, not amazing but gets the job done okay",
]

# Augment dataset
def augment_reviews(reviews, n=100):
    augmented = []
    for _ in range(n):
        review = np.random.choice(reviews)
        words  = review.split()
        if len(words) > 5 and np.random.random() > 0.5:
            idx = np.random.randint(1, len(words))
            words.insert(idx, np.random.choice(['really', 'quite', 'very', 'extremely', 'somewhat']))
        augmented.append(' '.join(words))
    return augmented

reviews = (augment_reviews(positive_reviews, 200) +
           augment_reviews(negative_reviews, 200) +
           augment_reviews(neutral_reviews,  100))
labels  = ['positive'] * 200 + ['negative'] * 200 + ['neutral'] * 100

df = pd.DataFrame({'review': reviews, 'sentiment': labels}).sample(frac=1, random_state=42).reset_index(drop=True)
df['review_length'] = df['review'].apply(lambda x: len(x.split()))

print(f"\n✅ Dataset: {len(df)} reviews")
print(df['sentiment'].value_counts().to_string())

# ── 2. TEXT PREPROCESSING ─────────────────────────────────────
stemmer   = PorterStemmer()
stop_words = set(stopwords.words('english')) - {'not', 'no', 'never', 'very', 'but'}

def preprocess_text(text):
    text  = text.lower()
    text  = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words and len(w) > 2]
    return ' '.join(words)

df['cleaned_review'] = df['review'].apply(preprocess_text)
print("\n✅ Text preprocessing done (lowercasing, stopword removal, stemming)")

# ── 3. TRAIN/TEST SPLIT ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned_review'], df['sentiment'], test_size=0.2,
    random_state=42, stratify=df['sentiment']
)
print(f"   Train: {len(X_train)} | Test: {len(X_test)}")

# ── 4. TRAIN MULTIPLE MODELS ──────────────────────────────────
models = {
    'Logistic Regression': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf',   LogisticRegression(max_iter=1000, random_state=42))
    ]),
    'Naive Bayes': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf',   MultinomialNB(alpha=0.1))
    ]),
    'SVM (LinearSVC)': Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ('clf',   LinearSVC(random_state=42, max_iter=2000))
    ]),
}

results = {}
print("\n" + "─" * 50)
print("  MODEL COMPARISON")
print("─" * 50)

for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    y_pred   = pipeline.predict(X_test)
    acc      = accuracy_score(y_test, y_pred)
    results[name] = {'model': pipeline, 'predictions': y_pred, 'accuracy': acc}
    print(f"\n🔹 {name}")
    print(f"   Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    print(classification_report(y_test, y_pred, target_names=['negative', 'neutral', 'positive']))

# Best model
best_name  = max(results, key=lambda k: results[k]['accuracy'])
best_model = results[best_name]['model']
print(f"\n🏆 Best Model: {best_name} (Accuracy: {results[best_name]['accuracy']:.4f})")

# ── 5. REAL-TIME PREDICTION DEMO ──────────────────────────────
sample_reviews = [
    "This product is absolutely fantastic, I love it so much!",
    "Terrible quality, broke after one day, total waste of money",
    "It is okay, does the job, nothing particularly special about it",
    "Amazing fast shipping and the quality exceeded my expectations",
    "Very disappointed with this purchase, not as described at all",
]

print("\n" + "─" * 50)
print("  LIVE PREDICTION DEMO")
print("─" * 50)
for review in sample_reviews:
    cleaned   = preprocess_text(review)
    sentiment = best_model.predict([cleaned])[0]
    emoji     = {"positive": "😊", "negative": "😞", "neutral": "😐"}[sentiment]
    print(f"\n  Review:    \"{review[:55]}...\"")
    print(f"  Sentiment: {emoji}  {sentiment.upper()}")

# ── 6. VISUALIZATIONS ─────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Sentiment Analysis Results", fontsize=16, fontweight='bold')

# Plot 1: Sentiment Distribution
colors = ['#e74c3c', '#3498db', '#2ecc71']
sentiment_counts = df['sentiment'].value_counts()
axes[0, 0].bar(sentiment_counts.index, sentiment_counts.values, color=colors, edgecolor='white', width=0.6)
axes[0, 0].set_title('Sentiment Distribution')
axes[0, 0].set_ylabel('Count')

# Plot 2: Model Accuracy Comparison
model_names = list(results.keys())
accuracies  = [results[m]['accuracy'] for m in model_names]
bars = axes[0, 1].barh(model_names, accuracies, color=['#3498db', '#e67e22', '#9b59b6'], height=0.5)
axes[0, 1].set_xlim(0, 1)
axes[0, 1].set_title('Model Accuracy Comparison')
axes[0, 1].set_xlabel('Accuracy')
for bar, acc in zip(bars, accuracies):
    axes[0, 1].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{acc:.3f}', va='center', fontsize=10)

# Plot 3: Confusion Matrix (Best Model)
cm = confusion_matrix(y_test, results[best_name]['predictions'],
                      labels=['negative', 'neutral', 'positive'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
            xticklabels=['Negative', 'Neutral', 'Positive'],
            yticklabels=['Negative', 'Neutral', 'Positive'])
axes[1, 0].set_title(f'Confusion Matrix ({best_name})')
axes[1, 0].set_ylabel('True Label')
axes[1, 0].set_xlabel('Predicted Label')

# Plot 4: Review Length Distribution by Sentiment
for sentiment, color in zip(['positive', 'negative', 'neutral'], colors):
    data = df[df['sentiment'] == sentiment]['review_length']
    axes[1, 1].hist(data, bins=15, alpha=0.6, label=sentiment, color=color)
axes[1, 1].set_title('Review Length by Sentiment')
axes[1, 1].set_xlabel('Word Count')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('project2_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Saved: project2_results.png")

print("\n" + "=" * 60)
print("  PROJECT 2 COMPLETE!")
print(f"  Best Model: {best_name}")
print(f"  Accuracy:   {results[best_name]['accuracy']*100:.1f}%")
print("  Techniques: TF-IDF, Logistic Regression,")
print("              Naive Bayes, SVM, NLTK Preprocessing")
print("=" * 60)
