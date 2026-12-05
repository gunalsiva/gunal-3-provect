
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

# 1. Load Dataset
data = pd.read_csv("amazon_reviews.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# 2. Clean Data
data = data.dropna(subset=["reviewText", "sentiment"])
data = data.drop_duplicates()

data["sentiment"] = (
    data["sentiment"].astype(str).str.lower().str.strip()
)

data = data[
    data["sentiment"].isin(["positive", "negative"])
]

# 3. Input and Output
X = data["reviewText"].astype(str)
y = data["sentiment"]

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Create Machine Learning Model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )),
    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])

# 6. Train Model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 7. Prediction
y_pred = model.predict(X_test)

# 8. Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

# 9. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 10. Confusion Matrix
cm = confusion_matrix(
    y_test, y_pred,
    labels=["negative", "positive"]
)

plt.figure(figsize=(6, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Sentiment Analysis Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0, 1], ["Negative", "Positive"])
plt.yticks([0, 1], ["Negative", "Positive"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j],
                 ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.show()

# 11. Test New Review
reviews = [
    "This product is very good and excellent",
    "Worst product, very poor quality"
]

predictions = model.predict(reviews)

print("\nNew Review Predictions:")

for review, prediction in zip(reviews, predictions):
    print(review, "=", prediction)

# 12. Save Model
import joblib

joblib.dump(model, "sentiment_model.pkl")

print("\nModel Saved Successfully!")
print("Week 3 Project Completed!")
