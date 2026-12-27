import sqlite3
import json
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


BASE = Path(__file__).resolve().parent.parent

DB = BASE / "data" / "care.db"
OUTPUT = BASE / "outputs"

OUTPUT.mkdir(exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 1. FEATURE ENGINEERING
# --------------------------------------------------

def build_features():

    conn = sqlite3.connect(DB)

    subscribers = pd.read_sql_query(
        "SELECT * FROM subscribers",
        conn
    )

    tickets = pd.read_sql_query(
        "SELECT * FROM tickets",
        conn
    )

    usage = pd.read_sql_query(
        "SELECT * FROM monthly_usage",
        conn
    )

    conn.close()

    # Ticket features
    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"],
        errors="coerce"
    )

    ticket_features = tickets.groupby(
        "subscriber_id"
    ).agg(
        tickets_90d=("ticket_id", "count"),
        avg_resolution_hours=(
            "resolution_hours", "mean"
        ),
        high_priority_tickets=(
            "priority",
            lambda x: (
                x.astype(str).str.lower() == "high"
            ).sum()
        )
    ).reset_index()

    # Usage features
    usage_features = usage.groupby(
        "subscriber_id"
    ).agg(
        usage_gb=("data_gb", "mean")
    ).reset_index()

    df = subscribers.merge(
        ticket_features,
        on="subscriber_id",
        how="left"
    )

    df = df.merge(
        usage_features,
        on="subscriber_id",
        how="left"
    )

    df["tickets_90d"] = df["tickets_90d"].fillna(0)

    df["high_priority_tickets"] = (
        df["high_priority_tickets"].fillna(0)
    )

    df["autopay"] = df["autopay"].astype(int)

    df["avg_resolution_hours"] = (
        df["avg_resolution_hours"].fillna(
            df["avg_resolution_hours"].median()
        )
    )

    df["usage_gb"] = df["usage_gb"].fillna(
        df["usage_gb"].median()
    )

    return df


# --------------------------------------------------
# 2. PREPROCESSING
# --------------------------------------------------

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "total_billed_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_gb"
]

CATEGORICAL_FEATURES = [
    "contract",
    "city"
]


def build_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


# --------------------------------------------------
# 3. MODEL DEFINITIONS
# --------------------------------------------------

def get_models():

    return {

        "lr": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "knn_k3": KNeighborsClassifier(n_neighbors=3),

        "knn_k5": KNeighborsClassifier(n_neighbors=5),

        "knn_k7": KNeighborsClassifier(n_neighbors=7),

        "knn_k9": KNeighborsClassifier(n_neighbors=9),

        "knn_k11": KNeighborsClassifier(n_neighbors=11),

        "dt_entropy": DecisionTreeClassifier(
            criterion="entropy",
            random_state=42
        ),

        "dt_gini": DecisionTreeClassifier(
            criterion="gini",
            random_state=42
        ),

        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=42
        ),

        "rf_10": RandomForestClassifier(
            n_estimators=10,
            random_state=42
        ),

        "rf_20": RandomForestClassifier(
            n_estimators=20,
            random_state=42
        ),

        "rf_50": RandomForestClassifier(
            n_estimators=50,
            random_state=42
        ),

        "rf_100": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "gb_0.1": GradientBoostingClassifier(
            learning_rate=0.1,
            random_state=42
        ),

        "gb_0.5": GradientBoostingClassifier(
            learning_rate=0.5,
            random_state=42
        ),

        "rf_balanced": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42
        )
    }


# --------------------------------------------------
# 4. MODEL TRAINING AND CROSS VALIDATION
# --------------------------------------------------

def train_models(X_train, y_train):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    trained_models = {}

    for name, model in get_models().items():

        print("Training:", name)

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc"
            },
            n_jobs=-1
        )

        pipeline.fit(X_train, y_train)

        trained_models[name] = pipeline

        results.append({
            "model": name,
            "cv_accuracy_mean": scores[
                "test_accuracy"
            ].mean(),
            "cv_recall_mean": scores[
                "test_recall"
            ].mean(),
            "cv_f1_mean": scores[
                "test_f1"
            ].mean(),
            "cv_roc_auc_mean": scores[
                "test_roc_auc"
            ].mean()
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT / "model_comparison.csv",
        index=False
    )

    return results_df, trained_models


# --------------------------------------------------
# 5. THRESHOLD OPTIMIZATION
# --------------------------------------------------

def optimize_threshold(model, X_train, y_train, X_test):

    probabilities = model.predict_proba(
        X_train
    )[:, 1]

    thresholds = np.arange(
        0.10,
        0.901,
        0.05
    )

    rows = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        rows.append({
            "threshold": threshold,
            "f1": f1_score(
                y_train,
                predictions,
                zero_division=0
            )
        })

    threshold_df = pd.DataFrame(rows)

    threshold_df.to_csv(
        OUTPUT / "threshold_comparison.csv",
        index=False
    )

    best_threshold = float(
        threshold_df.loc[
            threshold_df["f1"].idxmax(),
            "threshold"
        ]
    )

    test_probabilities = model.predict_proba(
        X_test
    )[:, 1]

    test_predictions = (
        test_probabilities >= best_threshold
    ).astype(int)

    return best_threshold, test_probabilities, test_predictions


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():

    print("\nPART D: CHURN MODEL")

    df = build_features()

    # Remove leakage columns
    excluded = [
        "subscriber_id",
        "name",
        "phone",
        "signup_date",
        "last_updated",
        "cancellation_reason",
        "retention_offer_declined",
        "churned"
    ]

    X = df.drop(
        columns=excluded,
        errors="ignore"
    )

    y = df["churned"].astype(int)

    X = X[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    print(
        "Training churn:",
        int(y_train.sum())
    )

    print(
        "Testing churn:",
        int(y_test.sum())
    )

    results, models = train_models(
        X_train,
        y_train
    )

    print("\nMODEL COMPARISON")

    print(
        results.sort_values(
            "cv_f1_mean",
            ascending=False
        ).to_string(index=False)
    )

    best_name = results.sort_values(
        "cv_f1_mean",
        ascending=False
    ).iloc[0]["model"]

    best_model = models[best_name]

    print("\nBest model:", best_name)

    threshold, probabilities, predictions = (
        optimize_threshold(
            best_model,
            X_train,
            y_train,
            X_test
        )
    )

    print("Optimized threshold:", threshold)

    metrics = {
        "model": best_name,
        "threshold": threshold,
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions,
            zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        )
    }

    with open(
        OUTPUT / "model_metrics.json",
        "w"
    ) as f:

        json.dump(metrics, f, indent=4)

    pd.DataFrame({
        "actual": y_test.values,
        "probability": probabilities,
        "prediction": predictions
    }).to_csv(
        OUTPUT / "test_predictions.csv",
        index=False
    )

    print("\nFINAL TEST METRICS")

    print(json.dumps(metrics, indent=4))

    print("\nCONFUSION MATRIX")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    joblib.dump(
        best_model,
        OUTPUT / "best_churn_model.pkl"
    )

    print("\nMODEL SAVED SUCCESSFULLY")


if __name__ == "__main__":
    main()