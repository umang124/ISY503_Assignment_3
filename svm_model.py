import os
import re
import joblib
import nltk
import pandas as pd
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- Load dataset (robust read) ---
with open('books/positive.review', 'r', encoding='utf-8', errors='ignore') as f:
    pos_lines = [ln.strip() for ln in f]
with open('books/negative.review', 'r', encoding='utf-8', errors='ignore') as f:
    neg_lines = [ln.strip() for ln in f]

# Drop empty lines
pos_lines = [x for x in pos_lines if x]
neg_lines = [x for x in neg_lines if x]

# --- Create DataFrame ---
df = pd.DataFrame({
    'raw_review': pos_lines + neg_lines,
    'label': [1] * len(pos_lines) + [0] * len(neg_lines)
})

# --- Stopwords & cleaner ---
# Download stopwords only if missing
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

STOP_WORDS = set(stopwords.words('english'))

def normalize_text(s: str) -> str:
    s = re.sub(r'<.*?>', '', s)          # remove HTML
    s = re.sub(r'[^a-zA-Z]', ' ', s)     # keep only letters
    s = s.lower().split()
    s = [w for w in s if w not in STOP_WORDS]
    return ' '.join(s)

df['raw_review'] = df['raw_review'].apply(normalize_text)
df = df[df['raw_review'].str.strip().astype(bool)].reset_index(drop=True)

# --- Vectorize text using TF-IDF ---
bow = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,          # reduce super-rare noise
    sublinear_tf=True  # log-scale TF helps linear models/SVM
)
X = bow.fit_transform(df['raw_review'])
y = df['label'].values

# --- Stratified train-test split ---
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# --- SVM + GridSearchCV ---
# Note: RBF with sparse TF-IDF can be heavy; including a small gamma grid.
param_grid = [
    {'kernel': ['linear'], 'C': [0.1, 1, 10], 'class_weight': ['balanced']},
    {'kernel': ['rbf'],    'C': [1, 10], 'gamma': ['scale', 0.1, 0.01], 'class_weight': ['balanced']},
]

search = GridSearchCV(
    SVC(),
    param_grid,
    cv=5,
    scoring='f1_macro',
    verbose=1,
    n_jobs=-1
)
search.fit(X_tr, y_tr)
clf = search.best_estimator_
print("Best Parameters:", search.best_params_)

# --- Predict and evaluate ---
y_hat = clf.predict(X_te)
acc = accuracy_score(y_te, y_hat)
cm = confusion_matrix(y_te, y_hat, labels=[0, 1])
report = classification_report(y_te, y_hat, target_names=['Negative', 'Positive'])
print("Accuracy:", acc)
print("Classification Report:\n", report)

# --- Save model and vectorizer ---
os.makedirs('models', exist_ok=True)
joblib.dump(clf, 'models/svm_sentiment_model.pkl')
joblib.dump(bow, 'models/tfidf_vectorizer.pkl')

# --- Plot confusion matrix (pure matplotlib) ---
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
