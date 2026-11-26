import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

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

def verify_preprocessing(modelling, train, validation):
    """Verify preprocessing statistics learned from training data."""

    print("\n" + "=" * 65)
    print("PART B3 - PREPROCESS WITHOUT LEAKAGE")
    print("=" * 65)

    X_train = train[FEATURES]
    X_validation = validation[FEATURES]

    # Create the same preprocessor used by the model pipelines
    preprocessor = build_preprocessor(
        NUMERIC_FEATURES,
        CATEGORICAL_FEATURES
    )

    print("\nBEFORE PREPROCESSING")

    print("Training input shape:", X_train.shape)
    print("Validation input shape:", X_validation.shape)

    print("\nTraining missing values:")

    missing_before = X_train.isna().sum()

    print(
        missing_before[missing_before > 0].to_string()
    )

    # Fit exclusively on training rows
    X_train_transformed = preprocessor.fit_transform(
        X_train
    )

    # Transform validation using existing training statistics
    X_validation_transformed = preprocessor.transform(
        X_validation
    )

    # Retrieve transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    print("\nAFTER PREPROCESSING")

    print(
        "Training transformed shape:",
        X_train_transformed.shape
    )

    print(
        "Validation transformed shape:",
        X_validation_transformed.shape
    )

    print("Total output columns:", len(feature_names))

    # Retrieve fitted numeric preprocessing steps
    numeric_pipeline = preprocessor.named_transformers_[
        "num"
    ]

    imputer = numeric_pipeline.named_steps["imputer"]
    scaler = numeric_pipeline.named_steps["scaler"]

    # Find the positions of age and tenure_months
    age_index = NUMERIC_FEATURES.index("age")

    tenure_index = NUMERIC_FEATURES.index(
        "tenure_months"
    )

    # Read statistics directly from fitted transformers
    learned_median_age = imputer.statistics_[age_index]

    learned_tenure_mean = scaler.mean_[tenure_index]

    full_data_tenure_mean = modelling[
        "tenure_months"
    ].mean()

    print("\nLEARNED PREPROCESSING STATISTICS")

    print(
        f"Median age learned by imputer: "
        f"{learned_median_age:.1f}"
    )

    print(
        f"Tenure mean learned by scaler: "
        f"{learned_tenure_mean:.2f}"
    )

    print(
        f"Full-data tenure mean: "
        f"{full_data_tenure_mean:.2f}"
    )

    # Inspect the fitted categorical transformers
    categorical_pipeline = preprocessor.named_transformers_[
        "cat"
    ]

    categorical_imputer = categorical_pipeline.named_steps[
        "imputer"
    ]

    encoder = categorical_pipeline.named_steps["encoder"]

    print("\nCATEGORICAL IMPUTATION STATISTICS")

    for feature, value in zip(
        CATEGORICAL_FEATURES,
        categorical_imputer.statistics_
    ):
        print(f"{feature}: {value}")

    print("\nONE-HOT ENCODING CATEGORY COUNTS")

    for feature, categories in zip(
        CATEGORICAL_FEATURES,
        encoder.categories_
    ):
        print(f"{feature}: {len(categories)} categories")

    print("\nTRANSFORMED FEATURE NAMES")

    for number, name in enumerate(feature_names, start=1):
        print(f"{number:2}. {name}")

    # Convert sparse matrices to dense arrays if necessary
    if hasattr(X_train_transformed, "toarray"):
        X_train_transformed = (
            X_train_transformed.toarray()
        )

    if hasattr(X_validation_transformed, "toarray"):
        X_validation_transformed = (
            X_validation_transformed.toarray()
        )

    # Verify that no missing or infinite values remain
    train_missing = np.isnan(
        X_train_transformed
    ).sum()

    validation_missing = np.isnan(
        X_validation_transformed
    ).sum()

    print("\nMISSING VALUE VERIFICATION")

    print(
        "Training missing values after transform:",
        train_missing
    )

    print(
        "Validation missing values after transform:",
        validation_missing
    )

    assert train_missing == 0
    assert validation_missing == 0

    assert np.isfinite(X_train_transformed).all()
    assert np.isfinite(X_validation_transformed).all()

    assert X_train_transformed.shape[1] == 31
    assert X_validation_transformed.shape[1] == 31

    assert len(feature_names) == 31

    print("\nAll preprocessing validation checks passed.")

    print("Imputer fitted on training rows only.")
    print("Scaler fitted on training rows only.")
    print("Encoder fitted on training rows only.")
    print("Validation rows were transformed without refitting.")
    print("Test rows were not used for preprocessing.")

    print("\nPreprocessing verification completed.")


def run_model_comparison(train, validation):
    """Compare baseline models and investigate decision tree overfitting."""

    print("\n" + "=" * 65)
    print("PART B4 - BASELINE, SIMPLE MODELS AND OVERFITTING")
    print("=" * 65)

    X_train = train[FEATURES]
    y_train = train[TARGET]
    X_validation = validation[FEATURES]
    y_validation = validation[TARGET]

    assert not set(FEATURES).intersection(LEAKAGE_COLUMNS)

    # Majority-class baseline: always predict retention.
    baseline_train = np.zeros(len(y_train), dtype=int)
    baseline_validation = np.zeros(len(y_validation), dtype=int)

    comparison_rows = [{
        "model": "Majority baseline",
        "train_accuracy": accuracy_score(y_train, baseline_train),
        "validation_accuracy": accuracy_score(y_validation, baseline_validation),
        "validation_precision": precision_score(y_validation, baseline_validation, zero_division=0),
        "validation_recall": recall_score(y_validation, baseline_validation, zero_division=0),
        "validation_f1": f1_score(y_validation, baseline_validation, zero_division=0)
    }]

    # Each model gets a fresh preprocessing pipeline fitted only on training rows.
    models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000)),
        ("Decision Tree", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE))
    ]

    for name, model in models:
        pipeline = build_model_pipeline(model)
        pipeline.fit(X_train, y_train)
        train_predictions = pipeline.predict(X_train)
        validation_predictions = pipeline.predict(X_validation)

        comparison_rows.append({
            "model": name,
            "train_accuracy": accuracy_score(y_train, train_predictions),
            "validation_accuracy": accuracy_score(y_validation, validation_predictions),
            "validation_precision": precision_score(y_validation, validation_predictions, zero_division=0),
            "validation_recall": recall_score(y_validation, validation_predictions, zero_division=0),
            "validation_f1": f1_score(y_validation, validation_predictions, zero_division=0)
        })

    for number, result in enumerate(comparison_rows, start=1):
        print(f"\n{number}. {result['model'].upper()}")
        print(f"Training accuracy: {result['train_accuracy']:.3f}")
        print(f"Validation accuracy: {result['validation_accuracy']:.3f}")
        print(f"Validation precision: {result['validation_precision']:.3f}")
        print(f"Validation recall: {result['validation_recall']:.3f}")
        print(f"Validation churn F1: {result['validation_f1']:.3f}")

    comparison = pd.DataFrame(comparison_rows)
    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    # Investigate how tree complexity affects generalisation.
    print("\n5. DECISION TREE DEPTH SWEEP")
    depth_results = []

    for depth in range(1, 11):
        pipeline = build_model_pipeline(
            DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        )
        pipeline.fit(X_train, y_train)
        train_predictions = pipeline.predict(X_train)
        validation_predictions = pipeline.predict(X_validation)

        train_accuracy = accuracy_score(y_train, train_predictions)
        validation_accuracy = accuracy_score(y_validation, validation_predictions)
        validation_f1 = f1_score(y_validation, validation_predictions, zero_division=0)

        depth_results.append({
            "max_depth": depth,
            "train_accuracy": train_accuracy,
            "validation_accuracy": validation_accuracy,
            "validation_f1": validation_f1,
            "accuracy_gap": train_accuracy - validation_accuracy
        })

    depth_table = pd.DataFrame(depth_results)
    print(depth_table.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    # Use validation F1, not training accuracy, to identify the best depth.
    # If F1 is tied, idxmax selects the first (shallower) depth.
    best = depth_table.loc[depth_table["validation_f1"].idxmax()]
    print("\nBEST DECISION TREE DEPTH")
    print(f"Best max_depth: {int(best['max_depth'])}")
    print(f"Best validation F1: {best['validation_f1']:.3f}")

    print("\nOVERFITTING VERIFICATION")
    print(f"Depth 1 training accuracy: {depth_table.iloc[0]['train_accuracy']:.3f}")
    print(f"Depth 10 training accuracy: {depth_table.iloc[-1]['train_accuracy']:.3f}")
    print(f"Depth 10 validation F1: {depth_table.iloc[-1]['validation_f1']:.3f}")

    assert depth_table["max_depth"].tolist() == list(range(1, 11))
    print("\nAll models used legitimate features only.")
    print("All model pipelines were fitted on training rows.")
    print("Model comparisons used validation rows only.")
    print("The test set was not used.")
    print("\nModel comparison and depth sweep completed.")

    return comparison, depth_table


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

    # B2(c) - Data leakage experiment
    run_leakage_experiment(train, validation)

    print("\nLeakage experiment completed.")

    # B3 - Preprocessing verification
    verify_preprocessing(
        modelling,
        train,
        validation
    )

    # B4 - Baseline models and overfitting
    run_model_comparison(train, validation)


if __name__ == "__main__":
    main()
