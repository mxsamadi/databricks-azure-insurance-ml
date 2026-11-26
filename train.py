import argparse
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    brier_score_loss
)
from xgboost import XGBClassifier

# Load Azure ML dataset
parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
args = parser.parse_args()

df = pd.read_csv(args.data)

print("Dataset shape:", df.shape)

# Define features and target
X = df.drop(columns=["has_claim"])
y = df["has_claim"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

categorical_features = [
    "state", "industry", "business_size"
]

numerical_features = [
    c for c in X.columns
    if c not in categorical_features
]

# Define candidate models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        n_jobs=2,
        eval_metric="logloss"
    )
}

# Train and evaluate models
with mlflow.start_run():

    for name, model in models.items():

        with mlflow.start_run(
            run_name=name, nested=True
        ):

            preprocessor = ColumnTransformer([
                ("num", StandardScaler(),
                 numerical_features),
                ("cat", OneHotEncoder(
                    handle_unknown="ignore"),
                 categorical_features)
            ])

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", model)
            ])

            pipeline.fit(X_train, y_train)

            probabilities = pipeline.predict_proba(
                X_test
            )[:, 1]

            predictions = pipeline.predict(X_test)

            metrics = {
                "roc_auc": roc_auc_score(
                    y_test, probabilities
                ),
                "pr_auc": average_precision_score(
                    y_test, probabilities
                ),
                "accuracy": accuracy_score(
                    y_test, predictions
                ),
                "brier_score": brier_score_loss(
                    y_test, probabilities
                )
            }

            mlflow.log_param("model_type", name)
            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(
                pipeline, "model"
            )

            print(f"\n{name}")

            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")