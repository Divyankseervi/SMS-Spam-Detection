"""
=============================================================================
SMS SPAM DETECTION
=============================================================================
Build an AI model to classify SMS messages as spam or legitimate (ham).
Techniques: TF-IDF / Word Embeddings with Naive Bayes, Logistic Regression, SVM
Dataset: SMS Spam Collection (UCI)
=============================================================================
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve
)
from sklearn.preprocessing import LabelEncoder
import joblib

try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    STOP_WORDS = set(stopwords.words('english'))
    HAS_NLTK = True
except:
    STOP_WORDS = set()
    HAS_NLTK = False

warnings.filterwarnings('ignore')

# ─── Configuration ───────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12


# ═════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════
def load_data():
    """Load the SMS Spam Collection dataset."""
    print("=" * 70)
    print("SMS SPAM DETECTION")
    print("=" * 70)

    data_dir = os.path.join(os.path.dirname(__file__), 'data')

    if not os.path.exists(data_dir):
        print("\n[INFO] Downloading dataset from Kaggle...")
        try:
            import kagglehub
            path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")
            print(f"[INFO] Dataset downloaded to: {path}")
            import shutil
            os.makedirs(data_dir, exist_ok=True)
            for f in os.listdir(path):
                src = os.path.join(path, f)
                dst = os.path.join(data_dir, f)
                if os.path.isfile(src):
                    shutil.copy2(src, dst)
                elif os.path.isdir(src):
                    if os.path.exists(dst):
                        shutil.rmtree(dst)
                    shutil.copytree(src, dst)
        except Exception as e:
            print(f"[WARNING] Could not download: {e}")
            print("[INFO] Please download from:")
            print("       https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
            print(f"       Extract to: {data_dir}")
            return None

    # Find the data file
    csv_path = None
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f.endswith('.csv') or f.endswith('.tsv') or f == 'SMSSpamCollection':
                csv_path = os.path.join(root, f)
                break

    print(f"\n[INFO] Loading data from: {csv_path}")

    # Try different encodings and formats
    df = None
    try:
        df = pd.read_csv(csv_path, encoding='latin-1')
    except:
        try:
            df = pd.read_csv(csv_path, sep='\t', header=None, names=['label', 'message'],
                             encoding='latin-1')
        except:
            df = pd.read_csv(csv_path, encoding='utf-8')

    # Clean column names
    if df is not None:
        # Handle different column naming conventions
        if 'v1' in df.columns and 'v2' in df.columns:
            df = df.rename(columns={'v1': 'label', 'v2': 'message'})
            # Drop extra columns if present
            df = df[['label', 'message']]
        elif len(df.columns) == 2:
            df.columns = ['label', 'message']
        elif len(df.columns) > 2:
            # Keep only first two meaningful columns
            df = df.iloc[:, :2]
            df.columns = ['label', 'message']

    print(f"[INFO] Dataset shape: {df.shape}")
    return df


# ═════════════════════════════════════════════════════════════════════════════
# 2. EXPLORATORY DATA ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
def perform_eda(df):
    """Comprehensive EDA for SMS Spam dataset."""
    print("\n" + "=" * 70)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    print(f"\nDataset Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nSample Data:")
    print(df.head(10).to_string())

    # Label distribution
    label_counts = df['label'].value_counts()
    label_pct = df['label'].value_counts(normalize=True) * 100

    print(f"\nLabel Distribution:")
    for label, count in label_counts.items():
        print(f"  {label}: {count} ({label_pct[label]:.1f}%)")

    # Add text features
    df['msg_length'] = df['message'].str.len()
    df['word_count'] = df['message'].str.split().str.len()
    df['has_url'] = df['message'].str.contains(r'http[s]?://|www\.', case=False, regex=True).astype(int)
    df['has_phone'] = df['message'].str.contains(r'\d{10,}|\d{3}[-.\s]\d{3}[-.\s]\d{4}', regex=True).astype(int)
    df['has_currency'] = df['message'].str.contains(r'[$£€¥]|\bfree\b', case=False, regex=True).astype(int)
    df['uppercase_ratio'] = df['message'].apply(lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1))
    df['digit_count'] = df['message'].str.count(r'\d')
    df['special_char_count'] = df['message'].str.count(r'[!?@#$%^&*]')

    # Plot 1: Label Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = ['#2ecc71', '#e74c3c']

    label_counts.plot(kind='bar', ax=axes[0], color=colors, edgecolor='black')
    axes[0].set_title('SMS Message Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Label')
    axes[0].set_ylabel('Count')
    axes[0].set_xticklabels(['Ham (Legitimate)', 'Spam'], rotation=0)
    for i, v in enumerate(label_counts.values):
        axes[0].text(i, v + 20, f'{v:,}', ha='center', fontweight='bold')

    axes[1].pie(label_counts.values, labels=['Ham', 'Spam'],
                autopct='%1.1f%%', colors=colors, startangle=90,
                explode=(0, 0.1), shadow=True, textprops={'fontsize': 14})
    axes[1].set_title('Ham vs Spam Proportion', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'label_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[SAVED] label_distribution.png")

    # Plot 2: Message Length Analysis
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Length by class
    for label, color in [('ham', '#2ecc71'), ('spam', '#e74c3c')]:
        data = df[df['label'] == label]['msg_length']
        axes[0, 0].hist(data, bins=50, alpha=0.6, color=color, label=label.capitalize(), edgecolor='black')
    axes[0, 0].set_title('Message Length Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].set_xlabel('Character Length')
    axes[0, 0].legend()

    # Word count by class
    for label, color in [('ham', '#2ecc71'), ('spam', '#e74c3c')]:
        data = df[df['label'] == label]['word_count']
        axes[0, 1].hist(data, bins=40, alpha=0.6, color=color, label=label.capitalize(), edgecolor='black')
    axes[0, 1].set_title('Word Count Distribution', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Word Count')
    axes[0, 1].legend()

    # Box plots
    df.boxplot(column='msg_length', by='label', ax=axes[1, 0], patch_artist=True,
               boxprops=dict(facecolor='steelblue', alpha=0.7))
    axes[1, 0].set_title('Message Length by Class', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Label')
    axes[1, 0].set_ylabel('Character Length')
    plt.sca(axes[1, 0])
    plt.title('Message Length by Class', fontsize=13, fontweight='bold')

    df.boxplot(column='word_count', by='label', ax=axes[1, 1], patch_artist=True,
               boxprops=dict(facecolor='coral', alpha=0.7))
    axes[1, 1].set_title('Word Count by Class', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Label')
    axes[1, 1].set_ylabel('Word Count')
    plt.sca(axes[1, 1])
    plt.title('Word Count by Class', fontsize=13, fontweight='bold')

    plt.suptitle('')  # Remove default suptitle from boxplot
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'message_length_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[SAVED] message_length_analysis.png")

    # Plot 3: Feature Comparison
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    features = ['uppercase_ratio', 'digit_count', 'special_char_count',
                'has_url', 'has_phone', 'has_currency']
    titles = ['Uppercase Ratio', 'Digit Count', 'Special Chars',
              'Contains URL', 'Contains Phone', 'Contains Currency/Free']

    for idx, (feat, title) in enumerate(zip(features, titles)):
        row, col = idx // 3, idx % 3
        means = df.groupby('label')[feat].mean()
        means.plot(kind='bar', ax=axes[row, col], color=colors, edgecolor='black')
        axes[row, col].set_title(f'{title} by Class', fontsize=11, fontweight='bold')
        axes[row, col].set_xticklabels(['Ham', 'Spam'], rotation=0)

    plt.suptitle('Feature Analysis: Ham vs Spam', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[SAVED] feature_analysis.png")

    # Plot 4: Word Clouds
    if HAS_WORDCLOUD:
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        ham_text = ' '.join(df[df['label'] == 'ham']['message'].values)
        spam_text = ' '.join(df[df['label'] == 'spam']['message'].values)

        wc_ham = WordCloud(width=800, height=400, background_color='white',
                           max_words=100, colormap='Greens').generate(ham_text)
        wc_spam = WordCloud(width=800, height=400, background_color='white',
                            max_words=100, colormap='Reds').generate(spam_text)

        axes[0].imshow(wc_ham, interpolation='bilinear')
        axes[0].set_title('Ham Messages - Word Cloud', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(wc_spam, interpolation='bilinear')
        axes[1].set_title('Spam Messages - Word Cloud', fontsize=14, fontweight='bold')
        axes[1].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'wordclouds.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("[SAVED] wordclouds.png")

    # Print statistics
    print(f"\n  Average message length - Ham: {df[df['label']=='ham']['msg_length'].mean():.0f}, "
          f"Spam: {df[df['label']=='spam']['msg_length'].mean():.0f}")
    print(f"  Average word count    - Ham: {df[df['label']=='ham']['word_count'].mean():.0f}, "
          f"Spam: {df[df['label']=='spam']['word_count'].mean():.0f}")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# 3. TEXT PREPROCESSING
# ═════════════════════════════════════════════════════════════════════════════
def preprocess_text(text):
    """Clean and preprocess SMS text."""
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    # Remove phone numbers
    text = re.sub(r'\b\d{10,}\b', '', text)
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    if STOP_WORDS:
        text = ' '.join(word for word in text.split() if word not in STOP_WORDS)

    # Stemming
    if HAS_NLTK:
        stemmer = PorterStemmer()
        text = ' '.join(stemmer.stem(word) for word in text.split())

    return text


def preprocess_data(df):
    """Preprocess the dataset."""
    print("\n" + "=" * 70)
    print("TEXT PREPROCESSING")
    print("=" * 70)

    # Encode labels
    df['label_encoded'] = (df['label'] == 'spam').astype(int)

    # Clean text
    print("\n[INFO] Cleaning and preprocessing messages...")
    df['clean_message'] = df['message'].apply(preprocess_text)

    # Remove empty messages
    df = df[df['clean_message'].str.len() > 0].copy()

    print(f"[INFO] Dataset shape after cleaning: {df.shape}")
    print(f"\nSample preprocessing:")
    for _, row in df.head(3).iterrows():
        print(f"  Original: {row['message'][:60]}...")
        print(f"  Cleaned:  {row['clean_message'][:60]}...")
        print()

    return df


# ═════════════════════════════════════════════════════════════════════════════
# 4. MODEL TRAINING & EVALUATION
# ═════════════════════════════════════════════════════════════════════════════
def train_and_evaluate(df):
    """Train and evaluate multiple models."""
    print("\n" + "=" * 70)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 70)

    # Split data
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df['clean_message'], df['label_encoded'],
        test_size=0.2, random_state=42, stratify=df['label_encoded']
    )

    print(f"\n[INFO] Training samples: {len(X_train_text)}")
    print(f"[INFO] Testing samples: {len(X_test_text)}")
    print(f"[INFO] Spam in train: {y_train.sum()} ({y_train.mean()*100:.1f}%)")

    # TF-IDF Vectorization
    print("\n[INFO] Applying TF-IDF Vectorization...")
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    X_train = tfidf.fit_transform(X_train_text)
    X_test = tfidf.transform(X_test_text)

    print(f"[INFO] TF-IDF Feature matrix shape: {X_train.shape}")

    # Define models
    models = {
        'Multinomial Naive Bayes': MultinomialNB(alpha=0.1),
        'Logistic Regression': LogisticRegression(
            max_iter=1000, C=1.0, random_state=42, class_weight='balanced'
        ),
        'Linear SVM': LinearSVC(
            max_iter=2000, C=1.0, random_state=42, class_weight='balanced'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=42,
            class_weight='balanced', n_jobs=-1
        )
    }

    results = {}

    for name, model in models.items():
        print(f"\n{'─' * 50}")
        print(f"Training: {name}")
        print(f"{'─' * 50}")

        # Train
        model.fit(X_train, y_train)

        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')

        # Predict
        y_pred = model.predict(X_test)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results[name] = {
            'accuracy': acc, 'precision': prec, 'recall': rec,
            'f1_score': f1,
            'cv_f1_mean': cv_scores.mean(), 'cv_f1_std': cv_scores.std(),
            'y_pred': y_pred
        }

        print(f"  Accuracy:     {acc:.4f}")
        print(f"  Precision:    {prec:.4f}")
        print(f"  Recall:       {rec:.4f}")
        print(f"  F1-Score:     {f1:.4f}")
        print(f"  CV F1 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam'], zero_division=0))

        # Save report
        report_path = os.path.join(OUTPUT_DIR, f'report_{name.lower().replace(" ", "_")}.txt')
        with open(report_path, 'w') as f:
            f.write(f"Classification Report - {name}\n{'='*60}\n")
            f.write(f"Accuracy: {acc:.4f}\nPrecision: {prec:.4f}\nRecall: {rec:.4f}\n")
            f.write(f"F1-Score: {f1:.4f}\nCV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n\n")
            f.write(classification_report(y_test, y_pred, target_names=['Ham', 'Spam'], zero_division=0))

    # ─── Visualizations ───────────────────────────────────────────────────

    # Plot 1: Model Comparison
    fig, ax = plt.subplots(figsize=(14, 7))
    metrics_names = ['accuracy', 'precision', 'recall', 'f1_score']
    metrics_df = pd.DataFrame({
        name: {k: v for k, v in vals.items() if k in metrics_names}
        for name, vals in results.items()
    }).T
    metrics_df.plot(kind='bar', ax=ax, width=0.8, edgecolor='black',
                    color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
    ax.set_title('Model Performance Comparison - SMS Spam Detection', fontsize=16, fontweight='bold')
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='lower right')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=7, padding=2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[SAVED] model_comparison.png")

    # Plot 2: Confusion Matrices
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))
    for idx, (name, vals) in enumerate(results.items()):
        cm = confusion_matrix(y_test, vals['y_pred'])
        sns.heatmap(cm, annot=True, fmt=',d', cmap='Blues',
                    xticklabels=['Ham', 'Spam'],
                    yticklabels=['Ham', 'Spam'],
                    ax=axes[idx])
        axes[idx].set_title(f'{name}', fontsize=10, fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')
    plt.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[SAVED] confusion_matrices.png")

    # Plot 3: Cross-Validation Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    cv_names = list(results.keys())
    cv_means = [results[n]['cv_f1_mean'] for n in cv_names]
    cv_stds = [results[n]['cv_f1_std'] for n in cv_names]
    colors_cv = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']

    bars = ax.bar(cv_names, cv_means, yerr=cv_stds, capsize=10,
                  color=colors_cv[:len(cv_names)], edgecolor='black', alpha=0.8)
    ax.set_title('Cross-Validation F1 Scores (5-Fold)', fontsize=14, fontweight='bold')
    ax.set_ylabel('F1 Score')
    for bar, mean, std in zip(bars, cv_means, cv_stds):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + std + 0.01,
                f'{mean:.3f}', ha='center', fontsize=10, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'cross_validation.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("[SAVED] cross_validation.png")

    # Plot 4: Most Important TF-IDF Features for Spam
    if hasattr(models['Logistic Regression'], 'coef_'):
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        feature_names = np.array(tfidf.get_feature_names_out())
        coefs = models['Logistic Regression'].coef_[0]

        # Top spam words
        top_spam_idx = np.argsort(coefs)[-20:]
        axes[0].barh(feature_names[top_spam_idx], coefs[top_spam_idx],
                     color='#e74c3c', edgecolor='black', alpha=0.8)
        axes[0].set_title('Top 20 Words Indicating SPAM', fontsize=13, fontweight='bold')
        axes[0].set_xlabel('TF-IDF Coefficient')

        # Top ham words
        top_ham_idx = np.argsort(coefs)[:20]
        axes[1].barh(feature_names[top_ham_idx], coefs[top_ham_idx],
                     color='#2ecc71', edgecolor='black', alpha=0.8)
        axes[1].set_title('Top 20 Words Indicating HAM', fontsize=13, fontweight='bold')
        axes[1].set_xlabel('TF-IDF Coefficient')

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'important_words.png'), dpi=150, bbox_inches='tight')
        plt.close()
        print("[SAVED] important_words.png")

    # Save best model
    best_model_name = max(results, key=lambda x: results[x]['f1_score'])
    best_model = models[best_model_name]
    print(f"\n{'═' * 70}")
    print(f"BEST MODEL: {best_model_name}")
    print(f"  F1-Score: {results[best_model_name]['f1_score']:.4f}")
    print(f"  Accuracy: {results[best_model_name]['accuracy']:.4f}")
    print(f"{'═' * 70}")

    joblib.dump(best_model, os.path.join(OUTPUT_DIR, 'best_model.pkl'))
    joblib.dump(tfidf, os.path.join(OUTPUT_DIR, 'tfidf_vectorizer.pkl'))
    print("\n[SAVED] best_model.pkl, tfidf_vectorizer.pkl")

    # ─── Demo Predictions ──────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("DEMO PREDICTIONS")
    print("=" * 70)

    test_messages = [
        "Hey, are you coming to the party tonight?",
        "CONGRATULATIONS! You've won a $1000 gift card! Call NOW to claim your prize!",
        "Meeting at 3pm tomorrow. Don't forget to bring the report.",
        "FREE entry to win $5000 cash! Text WIN to 80088 now!",
        "Can you pick up some milk on your way home?",
        "URGENT: Your account has been compromised. Click here to verify immediately!",
        "Happy birthday! Hope you have a wonderful day!",
        "You have been selected for a FREE vacation package worth $2000! Reply YES to claim."
    ]

    for msg in test_messages:
        clean = preprocess_text(msg)
        features = tfidf.transform([clean])
        prediction = best_model.predict(features)[0]
        label = "SPAM 🚫" if prediction == 1 else "HAM ✓"
        print(f"\n  [{label}] \"{msg[:70]}{'...' if len(msg) > 70 else ''}\"")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# MAIN EXECUTION
# ═════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    df = load_data()

    if df is not None:
        # EDA
        df = perform_eda(df)

        # Preprocess
        df = preprocess_data(df)

        # Train and evaluate
        results = train_and_evaluate(df)

        print("\n" + "=" * 70)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"All outputs saved to: {OUTPUT_DIR}")
        print("=" * 70)
