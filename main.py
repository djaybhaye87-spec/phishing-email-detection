import pandas as pd
import re
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# =========================
# Load Dataset
# =========================

# Example CSV format:
# text,label
# "Verify your bank account now",phishing
# "Meeting scheduled for tomorrow",safe

df = pd.read_csv("emails.csv")

# Convert labels into numbers
df['label'] = df['label'].map({
    'safe': 0,
    'phishing': 1
})

# =========================
# URL & Keyword Features
# =========================

def extract_features(text):
    urls = re.findall(r'(https?://\S+)', str(text))

    return {
        "url_count": len(urls),

        "has_ip_url": int(
            any(re.search(r'\d+\.\d+\.\d+\.\d+', url) for url in urls)
        ),

        "has_suspicious_words": int(
            any(word in str(text).lower()
                for word in [
                    'login',
                    'verify',
                    'bank',
                    'urgent',
                    'password',
                    'click',
                    'account'
                ])
        )
    }

# Create URL feature dataframe
feature_data = df['text'].apply(extract_features)
feature_df = pd.DataFrame(feature_data.tolist())

# =========================
# TF-IDF Text Features
# =========================

tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_text = tfidf.fit_transform(df['text'])

# Combine TF-IDF + URL features
X = hstack([X_text, feature_df.values])

y = df['label']

# =========================
# Train Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# Train Model
# =========================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# =========================
# Predictions
# =========================

y_pred = model.predict(X_test)

# =========================
# Accuracy
# =========================

accuracy = accuracy_score(y_test, y_pred)

print("\n=========================")
print(" PHISHING EMAIL DETECTOR ")
print("=========================\n")

print(f"Accuracy: {accuracy * 100:.2f}%")

# =========================
# Confusion Matrix
# =========================

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# =========================
# Classification Report
# =========================

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# Display Confusion Matrix
# =========================

ConfusionMatrixDisplay.from_estimator(
    model,
    X_test,
    y_test
)

plt.title("Confusion Matrix")
plt.show()

# =========================
# Test Custom Email
# =========================

def predict_email(email_text):

    url_features = extract_features(email_text)

    url_df = pd.DataFrame([url_features])

    text_features = tfidf.transform([email_text])

    combined_features = hstack([
        text_features,
        url_df.values
    ])

    prediction = model.predict(combined_features)[0]

    if prediction == 1:
        return "Phishing"
    else:
        return "Safe"

# =========================
# Example Prediction
# =========================

sample_email = """
URGENT!

Your bank account has been suspended.

Verify immediately:
http://fake-bank-login.com
"""

result = predict_email(sample_email)

print("\nSample Email Prediction:")
print(result)