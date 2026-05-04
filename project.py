# =========================
# Sentiment Analysis of Movie Reviews
# IMDB Movie Reviews
# =========================

import pandas as pd
import re
import nltk

from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ====================
# 1. Load Dataset & Data Exploration
# ====================

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")

df = pd.read_csv("IMDB Dataset.csv")

print("Dataset shape:", df.shape)
print("Class distribution:")
print(df["sentiment"].value_counts())

# ====================
# 2. Data Preprocessing
# ====================

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    # remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text()
    
    # remove punctuation & non-alphabetic characters
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # convert to lowercase
    text = text.lower()

    # tokenize
    words = text.split()

    # remove stopwords and apply lemmatization
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]

    return " ".join(words)

df["clean_review"] = df["review"].apply(preprocess_text)

# label encoding
df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})

X = df["clean_review"]
y = df["label"]

# ====================
# 3. Data Splitting (70% train, 10% validation, 20% test)
# ====================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=2/3,
    random_state=42,
    stratify=y_temp
)

print("\nTrain size:", len(X_train))
print("Validation size:", len(X_val))
print("Test size:", len(X_test))

# ====================
# 4. Feature Extraction
# ====================

vectorizers = {
    "TF-IDF": TfidfVectorizer(max_features=5000, ngram_range=(1, 2)),
    "Bag of Words": CountVectorizer(max_features=5000, ngram_range=(1, 2))
}

# ====================
# 5. Model Training and Validation
# ====================

model_params = {
    "Naive Bayes": [0.5, 1.0, 2.0],
    "Logistic Regression": [0.1, 1.0, 10.0],
    "SVM": [0.1, 1.0, 10.0]
}

def create_model(model_name, param):
    if model_name == "Naive Bayes":
        return MultinomialNB(alpha=param)
    if model_name == "Logistic Regression":
        return LogisticRegression(C=param, max_iter=1000, random_state=42)
    if model_name == "SVM":
        return LinearSVC(C=param, random_state=42)

results = []

for feature, vectorizer in vectorizers.items():
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)

    for model_name, params in model_params.items():
        for param in params:
            model = create_model(model_name, param)
            model.fit(X_train_vec, y_train)

            val_pred = model.predict(X_val_vec)

            results.append({
                "Feature": feature,
                "Model": model_name,
                "Param": param,
                "Accuracy": accuracy_score(y_val, val_pred),
                "Precision": precision_score(y_val, val_pred),
                "Recall": recall_score(y_val, val_pred),
                "F1-score": f1_score(y_val, val_pred)
            })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="F1-score", ascending=False)

print("\nValidation Results:")
print(results_df)
results_df.to_csv("validation_results.csv", index=False)

# ====================
# 6. Final Test Evaluation
# ====================

best = results_df.iloc[0]

best_feature = best["Feature"]
best_model = best["Model"]
best_param = best["Param"]

print("\nBest validation result:")
print(best)

X_train_val = pd.concat([X_train, X_val])
y_train_val = pd.concat([y_train, y_val])

final_vectorizer = vectorizers[best_feature]
X_train_val_vec = final_vectorizer.fit_transform(X_train_val)
X_test_vec = final_vectorizer.transform(X_test)

final_model = create_model(best_model, best_param)
final_model.fit(X_train_val_vec, y_train_val)

test_pred = final_model.predict(X_test_vec)

final_result = pd.DataFrame([{
    "Best Feature": best_feature,
    "Best Model": best_model,
    "Best Param": best_param,
    "Test Accuracy": accuracy_score(y_test, test_pred),
    "Test Precision": precision_score(y_test, test_pred),
    "Test Recall": recall_score(y_test, test_pred),
    "Test F1-score": f1_score(y_test, test_pred)
}])

print("\nFinal Test Result:")
print(final_result)

final_result.to_csv("final_test_result.csv", index=False)