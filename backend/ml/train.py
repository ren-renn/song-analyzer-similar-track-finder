import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "features.csv"
MODEL_DIR = ROOT / "backend" / "ml" / "artifacts"
RANDOM_STATE = 42

CANDIDATES = {
    "logistic_regression": LogisticRegression(max_iter=2000),
    "svm_rbf": SVC(kernel="rbf", C=10, gamma="scale", probability=True),
    "random_forest": RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE
    ),
}


def load_data():
    df = pd.read_csv(FEATURES)
    X = df.drop(columns=["file", "genre"])
    y = df["genre"]
    return X, y


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} rows, Test: {len(X_test)} rows\n")

    # Step 1: choose the model using cross-validation on the training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}

    for name, model in CANDIDATES.items():
        pipe = make_pipeline(StandardScaler(), clone(model))
        scores = cross_val_score(pipe, X_train, y_train, cv=cv)
        cv_results[name] = float(scores.mean())
        print(f"{name:22s} CV accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")

    best_name = max(cv_results, key=lambda name: cv_results[name])
    best_cv = cv_results[best_name]

    print(f"\nBest model by CV: {best_name} ({best_cv:.3f})")

    # Step 2: train the winner on all training data, then score the test set once
    best_pipe = make_pipeline(StandardScaler(), clone(CANDIDATES[best_name]))
    best_pipe.fit(X_train, y_train)
    preds = best_pipe.predict(X_test)
    test_acc = accuracy_score(y_test, preds)
    print(f"Held-out test accuracy: {test_acc:.3f}")

    print("\nClassification report:")
    print(classification_report(y_test, preds, digits=3))

    labels = sorted(y.unique())
    cm = pd.DataFrame(
        confusion_matrix(y_test, preds, labels=labels), index=labels, columns=labels
    )
    print("Confusion matrix (rows = true genre, columns = predicted):")
    print(cm.to_string())

    # Step 3: save the model and metrics
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": best_pipe, "feature_names": list(X.columns), "labels": labels},
        MODEL_DIR / "genre_model.joblib",
    )
    with (MODEL_DIR / "metrics.json").open("w") as f:
        json.dump(
            {
                "model": best_name,
                "cv_accuracy": best_cv,
                "test_accuracy": test_acc,
                "all_cv_accuracies": cv_results,
                "confusion_matrix": cm.to_dict(),
            },
            f,
            indent=2,
        )
    print(f"\nSaved model and metrics to {MODEL_DIR}")


if __name__ == "__main__":
    main()
