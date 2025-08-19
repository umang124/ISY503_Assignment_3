from flask import Flask, render_template, request
import joblib
import re
import nltk
from nltk.corpus import stopwords

# Initialize the Flask application
app = Flask(__name__)

# =========================
# Load trained ML artifacts
# =========================
# Logistic Regression classifier
clf = joblib.load('models/logistic_regression_model.pkl')

# Bag-of-Words vectorizer (used to convert text into numeric features)
bow = joblib.load('models/log_reg_vectorizer.pkl')

# =========================
# Prepare Stopwords
# =========================
# Download stopwords list from NLTK (only first time)
nltk.download('stopwords')

# Create a set of English stopwords for faster lookup
STOP_WORDS = set(stopwords.words('english'))

# =========================
# Text Preprocessing Function
# =========================
def normalize_text(s: str) -> str:
    """
    Cleans and normalizes the input text:
    1. Remove HTML tags
    2. Keep letters only (remove numbers, punctuation, symbols)
    3. Convert to lowercase
    4. Remove stopwords
    """
    s = re.sub(r'<.*?>', '', s)          # Remove HTML tags
    s = re.sub(r'[^a-zA-Z]', ' ', s)     # Keep only letters, replace others with space
    s = s.lower().split()                # Lowercase and tokenize (split into words)
    s = [w for w in s if w not in STOP_WORDS]  # Remove stopwords
    return ' '.join(s)                   # Join back into a cleaned string

# =========================
# Routes
# =========================
@app.route('/')
def home():
    """
    Renders the home page (index.html) with the form for sentiment prediction.
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles the form submission:
    1. Reads the raw review text from the form
    2. Cleans it using normalize_text
    3. Transforms it into a numerical vector using BoW
    4. Passes it to the trained model for prediction
    5. Returns the prediction (Positive / Negative) to the template
    """
    # Step 1: Get raw input from the HTML form
    raw_review = request.form.get('review', '')

    # Step 2: Preprocess text
    tidy_review = normalize_text(raw_review)

    # Step 3: Convert text to vector using trained BoW model
    encoded_review = bow.transform([tidy_review])

    # Step 4: Predict sentiment
    y_hat = clf.predict(encoded_review)

    # Step 5: Map numeric prediction to human-readable label
    polarity = 'Positive' if int(y_hat[0]) == 1 else 'Negative'

    # Step 6: Render template with prediction result
    return render_template('index.html', prediction_text=f'Sentiment: {polarity}')

# =========================
# Main Entry Point
# =========================
if __name__ == "__main__":
    # Debug=True enables auto-reload and detailed error messages during development
    app.run(debug=True)
