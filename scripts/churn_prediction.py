import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, GridSearchCV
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

def run_threshold_selection(
    tuned_logistic,
    tuned_forest,
    validation,
    test
):
    """Select thresholds on validation and evaluate on test."""

    print("\n" + "=" * 65)
    print("PART B6 - BUSINESS COST AND THRESHOLD SELECTION")
    print("=" * 65)

    X_validation = validation[FEATURES]
    y_validation = validation[TARGET]

    models = {
        "Logistic Regression": tuned_logistic,
        "Random Forest": tuned_forest
    }

    thresholds = np.round(
        np.arange(0.10, 0.91, 0.05),
        2
    )

    assert len(thresholds) == 17

    print("\nBUSINESS COST CONFIGURATION")
    print("False negative cost: INR 1200")
    print("False positive cost: INR 300")
    print("Validation rows:", len(validation))
    print("Thresholds evaluated per model:", len(thresholds))

    best_validation_results = []
    selected_thresholds = {}

    # ----------------------------------------
    # 1. Validation threshold optimisation
    # ----------------------------------------

    for model_name, pipeline in models.items():

        print("\n" + "-" * 65)
        print("VALIDATION THRESHOLD SWEEP:", model_name)
        print("-" * 65)

        class_index = list(
            pipeline.classes_
        ).index(1)

        probabilities = pipeline.predict_proba(
            X_validation
        )[:, class_index]

        threshold_results = []

        for threshold in thresholds:

            metrics = evaluate_threshold(
                y_validation,
                probabilities,
                threshold
            )

            threshold_results.append(metrics)

        threshold_table = pd.DataFrame(
            threshold_results
        )

        print(
            threshold_table.to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}"
            )
        )

        # Minimise cost. If costs tie, prefer higher recall.
        # If still tied, prefer the lower threshold.
        ranked_results = threshold_table.sort_values(
            by=["cost", "recall", "threshold"],
            ascending=[True, False, True]
        )

        best_result = ranked_results.iloc[0].to_dict()

        best_threshold = float(
            best_result["threshold"]
        )

        selected_thresholds[model_name] = best_threshold

        best_validation_results.append({
            "model": model_name,
            **best_result
        })

        print("\nOPTIMAL VALIDATION THRESHOLD")

        print(f"Model: {model_name}")
        print(f"Threshold: {best_threshold:.2f}")

        print(
            f"Minimum validation cost: "
            f"INR {int(best_result['cost']):,}"
        )

        print(
            f"Validation precision: "
            f"{best_result['precision']:.3f}"
        )

        print(
            f"Validation recall: "
            f"{best_result['recall']:.3f}"
        )

        print(
            f"Validation F1: "
            f"{best_result['f1']:.3f}"
        )

    validation_comparison = pd.DataFrame(
        best_validation_results
    )

    print("\nBEST VALIDATION RESULTS")

    print(
        validation_comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    # ----------------------------------------
    # 2. Select final model BEFORE test evaluation
    # ----------------------------------------

    ranked_models = validation_comparison.sort_values(
        by=["cost", "recall", "model"],
        ascending=[True, False, True]
    )

    selected_result = ranked_models.iloc[0]

    selected_model_name = selected_result["model"]

    selected_pipeline = models[
        selected_model_name
    ]

    selected_threshold = selected_thresholds[
        selected_model_name
    ]

    print("\n" + "=" * 65)
    print("FINAL MODEL SELECTION - BEFORE TEST EVALUATION")
    print("=" * 65)

    print("Selected model:", selected_model_name)

    print(
        f"Selected threshold: "
        f"{selected_threshold:.2f}"
    )

    print(
        f"Selected validation cost: "
        f"INR {int(selected_result['cost']):,}"
    )

    print("Selection criterion: minimum validation cost.")
    print("Model and threshold are now locked.")
    print("No test predictions have been generated yet.")

    # ----------------------------------------
    # 3. Held-out test evaluation
    # ----------------------------------------

    print("\n" + "=" * 65)
    print("HELD-OUT TEST EVALUATION")
    print("=" * 65)

    X_test = test[FEATURES]
    y_test = test[TARGET]

    assert len(test) == 480

    test_results = []
    test_probabilities = {}

    for model_name, pipeline in models.items():

        class_index = list(
            pipeline.classes_
        ).index(1)

        probabilities = pipeline.predict_proba(
            X_test
        )[:, class_index]

        test_probabilities[model_name] = probabilities

        threshold = selected_thresholds[model_name]

        metrics = evaluate_threshold(
            y_test,
            probabilities,
            threshold
        )

        test_results.append({
            "model": model_name,
            **metrics
        })

        print("\nMODEL:", model_name)
        print(f"Locked threshold: {threshold:.2f}")

        print("Confusion matrix:")
        print(
            f"TN={metrics['TN']}  "
            f"FP={metrics['FP']}"
        )

        print(
            f"FN={metrics['FN']}  "
            f"TP={metrics['TP']}"
        )

        print(
            f"Accuracy: {metrics['accuracy']:.3f}"
        )

        print(
            f"Precision: {metrics['precision']:.3f}"
        )

        print(
            f"Recall: {metrics['recall']:.3f}"
        )

        print(f"F1: {metrics['f1']:.3f}")

        print(
            f"Test business cost: "
            f"INR {metrics['cost']:,}"
        )

    test_comparison = pd.DataFrame(
        test_results
    )

    print("\nFINAL TEST MODEL COMPARISON")

    print(
        test_comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    # ----------------------------------------
    # 4. Business baseline comparisons
    # ----------------------------------------

    actual_churners = int((y_test == 1).sum())

    actual_retained = int((y_test == 0).sum())

    no_action_cost = 1200 * actual_churners

    offer_everyone_cost = 300 * actual_retained

    print("\nBUSINESS BASELINE COMPARISON")

    print("Test subscribers:", len(y_test))
    print("Actual churners:", actual_churners)
    print("Actual retained:", actual_retained)

    print(
        f"No-action baseline cost: "
        f"INR {no_action_cost:,}"
    )

    print(
        f"Offer-everyone baseline cost: "
        f"INR {offer_everyone_cost:,}"
    )

    selected_test_result = test_comparison.loc[
        test_comparison["model"] == selected_model_name
    ].iloc[0]

    selected_test_cost = int(
        selected_test_result["cost"]
    )

    savings = no_action_cost - selected_test_cost

    savings_percentage = (
        savings / no_action_cost * 100
    )

    print("\nSELECTED MODEL BUSINESS PERFORMANCE")

    print("Selected model:", selected_model_name)

    print(
        f"Selected threshold: {selected_threshold:.2f}"
    )

    print(
        f"Test cost: INR {selected_test_cost:,}"
    )

    print(
        f"Savings against no action: INR {savings:,}"
    )

    print(
        f"Percentage cost reduction: "
        f"{savings_percentage:.2f}%"
    )

    # ----------------------------------------
    # 5. Acceptance criteria
    # ----------------------------------------

    print("\nACCEPTANCE CRITERIA")

    cost_target = no_action_cost * 0.60

    cost_pass = selected_test_cost <= cost_target

    recall_pass = (
        selected_test_result["recall"] >= 0.55
    )

    f1_pass = (
        selected_test_result["f1"] >= 0.50
    )

    print(
        f"Test cost <= INR {cost_target:,.0f}: "
        f"{'PASS' if cost_pass else 'FAIL'}"
    )

    print(
        "Test recall >= 0.55: "
        f"{'PASS' if recall_pass else 'FAIL'}"
    )

    print(
        "Test F1 >= 0.50: "
        f"{'PASS' if f1_pass else 'FAIL'}"
    )

    if cost_pass and recall_pass and f1_pass:
        print("All B6 acceptance criteria passed.")
    else:
        print("One or more acceptance criteria not met.")

    print("\nModel selection remained based on validation cost.")
    print("No model was refitted on validation or test rows.")
    print("Thresholds were not modified using test results.")

    print("\nBusiness cost evaluation completed.")

    return {
        "model_name": selected_model_name,
        "pipeline": selected_pipeline,
        "threshold": selected_threshold,
        "test_probabilities": test_probabilities[
            selected_model_name
        ],
        "validation_results": validation_comparison,
        "test_results": test_comparison
    }


def evaluate_threshold(y_true, probabilities, threshold):
    """Calculate classification metrics and retention cost."""

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = 1200 * fn + 300 * fp

    return {
        "threshold": float(threshold),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "cost": int(cost)
    }

def run_hyperparameter_tuning(train):
    """Tune Logistic Regression and Random Forest using training-only CV."""

    print("\n" + "=" * 65)
    print("PART B5 - CROSS-VALIDATION AND HYPERPARAMETER TUNING")
    print("=" * 65)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    assert not set(FEATURES).intersection(LEAKAGE_COLUMNS)

    # Five-fold stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("\nCROSS-VALIDATION CONFIGURATION")
    print("Training rows:", len(X_train))
    print("Number of folds:", cv.n_splits)
    print("Shuffle:", cv.shuffle)
    print("Random state:", cv.random_state)
    print("Scoring metric: F1")

    # Verify fold distribution
    fold_results = []

    for fold, (fit_idx, val_idx) in enumerate(
        cv.split(X_train, y_train),
        start=1
    ):
        fold_results.append({
            "fold": fold,
            "fit_rows": len(fit_idx),
            "validation_rows": len(val_idx),
            "fit_churners": int(
                y_train.iloc[fit_idx].sum()
            ),
            "validation_churners": int(
                y_train.iloc[val_idx].sum()
            )
        })

    fold_table = pd.DataFrame(fold_results)

    print("\nCROSS-VALIDATION FOLD DISTRIBUTION")
    print(fold_table.to_string(index=False))

    # ----------------------------------------
    # 1. Logistic Regression tuning
    # ----------------------------------------

    print("\n1. LOGISTIC REGRESSION GRID SEARCH")

    logistic_pipeline = build_model_pipeline(
        LogisticRegression(max_iter=1000)
    )

    logistic_grid = {
        "model__C": [0.01, 0.1, 1, 10, 100]
    }

    logistic_search = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid=logistic_grid,
        scoring="f1",
        cv=cv,
        refit=True,
        n_jobs=1,
        verbose=1,
        error_score="raise"
    )

    logistic_search.fit(X_train, y_train)

    logistic_best_index = logistic_search.best_index_

    logistic_mean_f1 = logistic_search.best_score_

    logistic_std_f1 = logistic_search.cv_results_[
        "std_test_score"
    ][logistic_best_index]

    print("\nBEST LOGISTIC REGRESSION PARAMETERS")
    print(logistic_search.best_params_)

    print(f"Mean CV F1: {logistic_mean_f1:.3f}")
    print(f"Standard deviation: {logistic_std_f1:.3f}")

    logistic_results = pd.DataFrame(
        logistic_search.cv_results_
    )

    logistic_table = logistic_results[[
        "param_model__C",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]].rename(columns={
        "param_model__C": "C",
        "mean_test_score": "mean_cv_f1",
        "std_test_score": "std_cv_f1",
        "rank_test_score": "rank"
    })

    print("\nLOGISTIC REGRESSION SEARCH RESULTS")

    print(
        logistic_table.sort_values("rank").to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    # ----------------------------------------
    # 2. Random Forest tuning
    # ----------------------------------------

    print("\n2. RANDOM FOREST GRID SEARCH")

    forest_pipeline = build_model_pipeline(
        RandomForestClassifier(
            random_state=RANDOM_STATE
        )
    )

    forest_grid = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5]
    }

    forest_search = GridSearchCV(
        estimator=forest_pipeline,
        param_grid=forest_grid,
        scoring="f1",
        cv=cv,
        refit=True,
        n_jobs=1,
        verbose=1,
        error_score="raise"
    )

    forest_search.fit(X_train, y_train)

    forest_best_index = forest_search.best_index_

    forest_mean_f1 = forest_search.best_score_

    forest_std_f1 = forest_search.cv_results_[
        "std_test_score"
    ][forest_best_index]

    print("\nBEST RANDOM FOREST PARAMETERS")
    print(forest_search.best_params_)

    print(f"Mean CV F1: {forest_mean_f1:.3f}")
    print(f"Standard deviation: {forest_std_f1:.3f}")

    forest_results = pd.DataFrame(
        forest_search.cv_results_
    )

    forest_table = forest_results[[
        "param_model__n_estimators",
        "param_model__max_depth",
        "param_model__max_features",
        "mean_test_score",
        "std_test_score",
        "rank_test_score"
    ]].rename(columns={
        "param_model__n_estimators": "n_estimators",
        "param_model__max_depth": "max_depth",
        "param_model__max_features": "max_features",
        "mean_test_score": "mean_cv_f1",
        "std_test_score": "std_cv_f1",
        "rank_test_score": "rank"
    })

    print("\nTOP 10 RANDOM FOREST CONFIGURATIONS")

    print(
        forest_table.sort_values("rank").head(10).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    # ----------------------------------------
    # 3. Best-model comparison
    # ----------------------------------------

    comparison = pd.DataFrame([
        {
            "model": "Logistic Regression",
            "parameter_combinations": len(logistic_results),
            "cv_fits": len(logistic_results) * cv.n_splits,
            "mean_cv_f1": logistic_mean_f1,
            "std_cv_f1": logistic_std_f1
        },
        {
            "model": "Random Forest",
            "parameter_combinations": len(forest_results),
            "cv_fits": len(forest_results) * cv.n_splits,
            "mean_cv_f1": forest_mean_f1,
            "std_cv_f1": forest_std_f1
        }
    ])

    print("\nCROSS-VALIDATION MODEL COMPARISON")

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    best_mean_model = comparison.loc[
        comparison["mean_cv_f1"].idxmax(),
        "model"
    ]

    consistent_model = comparison.loc[
        comparison["std_cv_f1"].idxmin(),
        "model"
    ]

    print("\nCROSS-VALIDATION INTERPRETATION")

    print("Highest mean CV F1:", best_mean_model)
    print("Lowest CV standard deviation:", consistent_model)

    total_cv_fits = comparison["cv_fits"].sum()

    print("\nTotal parameter combinations:",
          len(logistic_results) + len(forest_results))

    print("Total cross-validation fits:", total_cv_fits)

    assert len(logistic_results) == 5
    assert len(forest_results) == 45
    assert total_cv_fits == 250

    print("\nAll hyperparameter searches used training rows only.")
    print("Preprocessing was fitted separately inside each CV fold.")
    print("Best pipelines were refitted on the complete training set.")
    print("External validation and test sets were not used.")
    print("Final production model selection is reserved for B6.")

    print("\nHyperparameter tuning completed.")

    return (
        logistic_search.best_estimator_,
        forest_search.best_estimator_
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


def explain_persist_and_score(tuned_logistic, tuned_forest, final_result, test):
    """Explain fitted models and save the validation-selected pipeline."""
    print("\n" + "=" * 65)
    print("PART B7 - EXPLAIN, PERSIST AND SCORE")
    print("=" * 65)

    forest_names = tuned_forest.named_steps["preprocessor"].get_feature_names_out()
    importances = tuned_forest.named_steps["model"].feature_importances_
    assert len(forest_names) == len(importances) == 31
    assert np.isclose(importances.sum(), 1.0)
    importance_table = pd.DataFrame({
        "feature": forest_names,
        "importance": importances
    }).sort_values("importance", ascending=False)
    print("\nTOP FIVE RANDOM FOREST FEATURE IMPORTANCES")
    print(importance_table.head(5).to_string(index=False,
          float_format=lambda value: f"{value:.6f}"))
    print("Importance indicates contribution to tree splits, not direction or causation.")

    logistic_names = tuned_logistic.named_steps["preprocessor"].get_feature_names_out()
    coefficients = tuned_logistic.named_steps["model"].coef_[0]
    assert list(tuned_logistic.classes_) == [0, 1]
    assert len(logistic_names) == len(coefficients) == 31
    coefficient_table = pd.DataFrame({
        "feature": logistic_names,
        "coefficient": coefficients
    })
    print("\nLOGISTIC REGRESSION COEFFICIENTS")
    print(coefficient_table.to_string(index=False,
          float_format=lambda value: f"{value:+.6f}"))
    print("\nTHREE BUSINESS-RELEVANT COEFFICIENT SIGNS")
    for feature, description in [
        ("num__support_calls_90d", "More support calls"),
        ("num__tenure_months", "Longer subscriber tenure"),
        ("num__n_failed_6m", "More failed recharges")
    ]:
        coefficient = float(coefficient_table.loc[
            coefficient_table["feature"] == feature, "coefficient"
        ].iloc[0])
        direction = ("higher" if coefficient > 0 else
                     "lower" if coefficient < 0 else "unchanged")
        print(f"{feature}: {coefficient:+.6f} | {description}: "
              f"{direction} predicted churn odds, holding other features constant.")

    # Reuse the B6 selection; never select or refit using test rows.
    pipeline = final_result["pipeline"]
    threshold = float(final_result["threshold"])
    model_name = final_result["model_name"]
    original_probabilities = np.asarray(final_result["test_probabilities"])
    original_predictions = (original_probabilities >= threshold).astype(int)
    output_dir = Path(__file__).resolve().parent.parent / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "churn_model.joblib"
    metadata_path = output_dir / "churn_threshold.json"
    scores_path = output_dir / "test_scores.csv"

    joblib.dump(pipeline, model_path)
    metadata = {
        "model_name": model_name,
        "threshold": threshold,
        "positive_class": 1,
        "decision_rule": "churn_probability >= threshold",
        "features": list(FEATURES),
        "snapshot_date": "2026-03-31",
        "selection_criterion": "minimum validation business cost"
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    # Only load the trusted model just generated by this script.
    reloaded = joblib.load(model_path)
    restored_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert restored_metadata == metadata
    class_index = list(reloaded.classes_).index(restored_metadata["positive_class"])
    reloaded_probabilities = reloaded.predict_proba(test[FEATURES])[:, class_index]
    reloaded_predictions = (reloaded_probabilities >= restored_metadata["threshold"]).astype(int)
    np.testing.assert_array_equal(original_probabilities, reloaded_probabilities)
    np.testing.assert_array_equal(original_predictions, reloaded_predictions)
    print("\nMODEL PERSISTENCE AND RELOAD VERIFICATION")
    print("Selected model:", model_name)
    print(f"Locked threshold: {threshold:.2f}")
    print("Saved pipeline: outputs/churn_model.joblib")
    print("Saved threshold metadata: outputs/churn_threshold.json")
    print("Identical test probabilities after reload: PASS")
    print("Identical threshold-based test predictions after reload: PASS")
    print(f"Maximum absolute probability difference: {np.max(np.abs(original_probabilities - reloaded_probabilities)):.12f}")

    scores = pd.DataFrame({
        "subscriber_id": test["subscriber_id"].to_numpy(),
        "churn_probability": reloaded_probabilities,
        "churned": test[TARGET].to_numpy()
    })
    assert scores.shape == (480, 3)
    assert scores["subscriber_id"].is_unique
    assert not scores.isna().any().any()
    assert scores["churn_probability"].between(0, 1).all()
    assert int(scores["churned"].sum()) == 103
    scores.to_csv(scores_path, index=False)
    saved_scores = pd.read_csv(scores_path)
    pd.testing.assert_frame_equal(scores.reset_index(drop=True), saved_scores,
                                  check_dtype=False, check_exact=True)
    print("\nTEST SCORE FILE VERIFICATION")
    print("Saved scores: outputs/test_scores.csv")
    print("Rows:", len(scores))
    print("Columns:", ", ".join(scores.columns))
    print("Unique subscriber IDs:", scores["subscriber_id"].nunique())
    print("Missing values:", int(scores.isna().sum().sum()))
    print("Actual churners:", int(scores["churned"].sum()))
    print("Retention alerts:", int(reloaded_predictions.sum()))
    print("\nFIRST FIVE TEST SCORES")
    print(scores.head().to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("\nNo imputer, scaler, encoder or model was fitted on test rows.")
    print("Threshold selection used validation rows only.")
    print("Reload verification and scoring used inference only.")
    print("All B7 persistence and score checks passed.")


def main():
    
    print("=" * 65)
    print("PART B2(c) - DATA LEAKAGE EXPERIMENT")
    print("=" * 65)

    modelling = build_modelling_table()

    train, validation, test = split_modelling_table(
        modelling
    )

    print("\nTraining rows:", len(train))
    print("Validation rows:", len(validation))

    # B2(c) - Leakage experiment
    run_leakage_experiment(train, validation)

    print("\nLeakage experiment completed.")

    # B3 - Preprocessing
    verify_preprocessing(
        modelling,
        train,
        validation
    )

    # B4 - Model comparison
    run_model_comparison(
        train,
        validation
    )

    # B5 - Hyperparameter tuning
    tuned_logistic, tuned_forest = (
        run_hyperparameter_tuning(train)
    )

    # B6 - Threshold selection and test evaluation
    final_result = run_threshold_selection(
        tuned_logistic,
        tuned_forest,
        validation,
        test
    )

    # B7 - Explain, persist and score the locked model
    explain_persist_and_score(tuned_logistic, tuned_forest, final_result, test)


if __name__ == "__main__":
    main()
