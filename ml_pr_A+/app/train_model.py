"""Train and save the Team 38 model for the app (run once, on your laptop).

It repeats the Week 3 notebook exactly: same preprocessing, same 80/20 stratified split
(random_state = 42), same Pipeline (StandardScaler on 7 columns + SVM, RBF kernel,
class_weight = "balanced"). It does NOT retrain anything in the app: the app only loads
model.joblib.

Usage (bank-full.csv in the same folder):
    python train_model.py
Takes about 1-2 minutes. Check that the printed test F1 is 0.456, as in the notebook.
"""
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from preprocess import SCALE_COLS, build_features, features_for_model

df = pd.read_csv("bank-full.csv", sep=";")
X = build_features(df.drop(columns=["y"]))
y = (df["y"] == "yes").astype(int)
print("Features:", X.shape[1], "(should be 41)")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,
                                                    stratify=y)

pre = ColumnTransformer([("scale", StandardScaler(), SCALE_COLS)], remainder="passthrough")
model = Pipeline([("pre", pre), ("model", SVC(kernel="rbf", class_weight="balanced"))])
print("Training the SVM (about 1 minute)...")
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"Test accuracy  {accuracy_score(y_test, pred):.3f}   (notebook: 0.826)")
print(f"Test precision {precision_score(y_test, pred):.3f}   (notebook: 0.359)")
print(f"Test recall    {recall_score(y_test, pred):.3f}   (notebook: 0.624)")
print(f"Test F1        {f1_score(y_test, pred):.3f}   (notebook: 0.456)")

joblib.dump({"model": model, "columns": list(X.columns),
             "sklearn_version": sklearn.__version__}, "model.joblib", compress=3)
print("Saved model.joblib with scikit-learn", sklearn.__version__,
      "-> put this version in requirements.txt")

# The two demo examples from DEMO.md, so you know the answers before the exam
example_1 = dict(age=35, job="blue-collar", marital="married", education="primary",
                 default="no", balance=200, housing="yes", loan="yes", contact="unknown",
                 day=20, month="may", campaign=5, pdays=-1, previous=0, poutcome="unknown")
example_2 = {**example_1, "pdays": 90, "previous": 1, "poutcome": "success",
             "month": "oct", "contact": "cellular", "campaign": 1}
examples = pd.DataFrame([example_1, example_2])
print("Demo examples (expected [0, 1]):",
      model.predict(features_for_model(examples, list(X.columns))).tolist())
