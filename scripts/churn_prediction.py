import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from churn_features import (
    build_modelling_table,
    split_modelling_table,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    TARGET,
    LEAKAGE_COLUMNS,
    RANDOM_STATE
)


def build_preprocessor(numeric_features, categorical_features):
    """Create preprocessing steps for numeric and categorical data."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessor


def build_model_pipeline(
    model,
    numeric_features=None,
    categorical_features=None
):
    """Combine preprocessing and a model into one pipeline."""

    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES

    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                numeric_features,
                categorical_features
            )
        ),
        ("model", model)
    ])


def run_leakage_experiment(train, validation):
    """Compare Random Forest performance with and without leakage."""

    y_train = train[TARGET]
    y_validation = validation[TARGET]

    # Experiment 1: Include information from the future
    leaky_numeric = NUMERIC_FEATURES + [
        "next_cycle_recharge_inr"
    ]

    leaky_categorical = CATEGORICAL_FEATURES + [
        "closure_request_logged"
    ]

    leaky_features = leaky_numeric + leaky_categorical

    X_train_leaky = train[leaky_features]
    X_validation_leaky = validation[leaky_features]

    print("\nEXPERIMENT 1 - WITH DATA LEAKAGE")

    print("Numeric features:", len(leaky_numeric))
    print("Categorical features:", len(leaky_categorical))

    print(
        "Missing next-cycle recharge values in training:",
        X_train_leaky["next_cycle_recharge_inr"].isna().sum()
    )

    # Leave missing next-cycle recharge values unchanged.
    # The median imputer inside the pipeline handles them.

    leaky_pipeline = build_model_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),
        numeric_features=leaky_numeric,
        categorical_features=leaky_categorical
    )

    leaky_pipeline.fit(X_train_leaky, y_train)

    leaky_predictions = leaky_pipeline.predict(
        X_validation_leaky
    )

    leaky_accuracy = accuracy_score(
        y_validation, leaky_predictions
    )

    leaky_f1 = f1_score(
        y_validation, leaky_predictions,
        zero_division=0
    )

    print(f"Validation accuracy: {leaky_accuracy:.3f}")
    print(f"Validation churn F1: {leaky_f1:.3f}")

    # Experiment 2: Use only legitimate prediction-time features
    print("\nEXPERIMENT 2 - WITHOUT DATA LEAKAGE")

    X_train = train[FEATURES]
    X_validation = validation[FEATURES]

    assert not set(FEATURES).intersection(LEAKAGE_COLUMNS)

    clean_pipeline = build_model_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        )
    )

    clean_pipeline.fit(X_train, y_train)

    clean_predictions = clean_pipeline.predict(
        X_validation
    )

    clean_accuracy = accuracy_score(
        y_validation, clean_predictions
    )

    clean_f1 = f1_score(
        y_validation, clean_predictions,
        zero_division=0
    )

    print("Numeric features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))

    print(f"Validation accuracy: {clean_accuracy:.3f}")
    print(f"Validation churn F1: {clean_f1:.3f}")

    # Compare both experiments
    results = pd.DataFrame([
        {
            "experiment": "With leakage",
            "features": len(leaky_features),
            "accuracy": leaky_accuracy,
            "churn_f1": leaky_f1
        },
        {
            "experiment": "Without leakage",
            "features": len(FEATURES),
            "accuracy": clean_accuracy,
            "churn_f1": clean_f1
        }
    ])

    print("\nLEAKAGE EXPERIMENT COMPARISON")

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    print("\nINCREASE CAUSED BY LEAKAGE")

    print(
        f"Accuracy increase: "
        f"{(leaky_accuracy - clean_accuracy) * 100:.2f} "
        "percentage points"
    )

    print(
        f"Churn F1 increase: "
        f"{leaky_f1 - clean_f1:.3f}"
    )

    print("\nBoth pipelines were fitted on training rows only.")
    print("Both models were evaluated on validation rows only.")
    print("The test set was not used.")
    print("The leaky model will not be saved or deployed.")

    return results


def main():

    print("=" * 65)
    print("PART B2(c) - DATA LEAKAGE EXPERIMENT")
    print("=" * 65)

    modelling = build_modelling_table()

    train, validation, _ = split_modelling_table(
        modelling
    )

    print("\nTraining rows:", len(train))
    print("Validation rows:", len(validation))

    run_leakage_experiment(train, validation)

    print("\nLeakage experiment completed.")


if __name__ == "__main__":
    main()
