import os
import re
import joblib
import nltk
import pandas as pd
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- Load data files ---
with open('books/positive.review', 'r', encoding='utf-8', errors='ignore') as f:
    pos_lines = [ln.strip() for ln in f]
with open('books/negative.review', 'r', encoding='utf-8', errors='ignore') as f:
    neg_lines = [ln.strip() for ln in f]

# Remove empty lines (optional but tidy)
pos_lines = [x for x in pos_lines if x]
neg_lines = [x for x in neg_lines if x]

# Combine into a single frame
df = pd.DataFrame({
    'raw_review': pos_lines + neg_lines,
    'label': [1] * len(pos_lines) + [0] * len(neg_lines)
})

# --- Text preprocessing ---
# Download stopwords only if missing
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

STOP_WORDS = set(stopwords.words('english'))

def normalize_text(s: str) -> str:
    s = re.sub(r'<.*?>', '', s)          # remove HTML markup
    s = re.sub(r'[^a-zA-Z]', ' ', s)     # keep alphabetic characters
    s = s.lower().split()                 # lowercase + tokenization
    s = [w for w in s if w not in STOP_WORDS]  # drop stopwords
    return ' '.join(s)

df['raw_review'] = df['raw_review'].apply(normalize_text)
df = df[df['raw_review'].str.strip().astype(bool)].reset_index(drop=True)

# --- Vectorization (TF-IDF) ---
bow = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
X = bow.fit_transform(df['raw_review'])
y = df['label']

# --- Train/test split ---
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- Model training (Logistic Regression) ---
clf = LogisticRegression(class_weight='balanced', max_iter=1000)
clf.fit(X_tr, y_tr)

# --- Predictions & evaluation ---
y_hat = clf.predict(X_te)
acc = accuracy_score(y_te, y_hat)
cm = confusion_matrix(y_te, y_hat, labels=[0, 1])
report = classification_report(y_te, y_hat, target_names=['Negative', 'Positive'])

print("Accuracy:", acc)
print("Classification Report:\n", report)

# --- Save artifacts for the Flask app ---
os.makedirs('models', exist_ok=True)
joblib.dump(clf, 'models/logistic_regression_model.pkl')
joblib.dump(bow, 'models/log_reg_vectorizer.pkl')

# --- Confusion matrix visualization (matplotlib only) ---
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest')
plt.title('Confusion Matrix')
plt.colorbar()
plt.xticks([0, 1], ['Negative', 'Positive'], rotation=45, ha='right')
plt.yticks([0, 1], ['Negative', 'Positive'])

thresh = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha='center', va='center',
                 color='white' if cm[i, j] > thresh else 'black')

plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.show()
