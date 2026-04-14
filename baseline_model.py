# baseline_model.py
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Load dataset
print("Loading dataset...")
dataset = load_dataset("imdb")

train_texts = dataset["train"]["text"]
train_labels = dataset["train"]["label"]
test_texts = dataset["test"]["text"]
test_labels = dataset["test"]["label"]

# Convert text to TF-IDF features
print("Extracting TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)

# Train logistic regression
print("Training logistic regression...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, train_labels)

# Evaluate
print("Evaluating...")
predictions = model.predict(X_test)
accuracy = accuracy_score(test_labels, predictions)
print(f"\nBaseline Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(test_labels, predictions, target_names=["Negative", "Positive"]))

# Save the model and vectorizer
os.makedirs("models", exist_ok=True)
with open("models/baseline_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel saved to models/")