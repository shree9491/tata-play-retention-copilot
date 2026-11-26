from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


ROOT = Path(__file__).resolve().parent.parent

SUBSCRIBERS_PATH = ROOT / "data" / "clean" / "subscribers.csv"

RANDOM_STATE = 42

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]


def load_subscribers():
    """Load and validate the cleaned subscriber dataset."""

    subscribers = pd.read_csv(SUBSCRIBERS_PATH)

    required_columns = [
        "subscriber_id",
        *CLUSTER_FEATURES,
        "churned"
    ]

    assert all(
        column in subscribers.columns
        for column in required_columns
    )

    assert len(subscribers) == 2400

    assert subscribers["subscriber_id"].is_unique

    assert subscribers[CLUSTER_FEATURES].isna().sum().sum() == 0

    assert subscribers["churned"].isin([0, 1]).all()

    print("\nDATASET VERIFICATION")

    print("Dataset:", "data/clean/subscribers.csv")
    print("Total subscribers:", len(subscribers))

    print(
        "Unique subscriber IDs:",
        subscribers["subscriber_id"].nunique()
    )

    print(
        "Missing clustering feature values:",
        subscribers[CLUSTER_FEATURES].isna().sum().sum()
    )

    print("\nCLUSTERING FEATURES")

    for number, feature in enumerate(
        CLUSTER_FEATURES,
        start=1
    ):
        print(f"{number}. {feature}")

    assert "churned" not in CLUSTER_FEATURES
    assert "next_cycle_recharge_inr" not in CLUSTER_FEATURES
    assert "closure_request_logged" not in CLUSTER_FEATURES

    print("\nTarget and future-information columns excluded.")

    return subscribers


def standardize_features(subscribers):
    """Standardize the three clustering features."""

    X = subscribers[CLUSTER_FEATURES].copy()

    print("\nBEFORE STANDARDIZATION")

    print(
        X.describe().to_string(
            float_format=lambda value: f"{value:.3f}"
        )
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    scaling_statistics = pd.DataFrame({
        "feature": CLUSTER_FEATURES,
        "original_mean": scaler.mean_,
        "original_std": scaler.scale_,
        "scaled_mean": X_scaled.mean(axis=0),
        "scaled_std": X_scaled.std(axis=0, ddof=0)
    })

    print("\nSTANDARDIZATION STATISTICS")

    print(
        scaling_statistics.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nScaled feature matrix shape:", X_scaled.shape)

    assert X_scaled.shape == (2400, 3)

    assert np.isfinite(X_scaled).all()

    assert np.allclose(
        X_scaled.mean(axis=0),
        0,
        atol=1e-10
    )

    assert np.allclose(
        X_scaled.std(axis=0, ddof=0),
        1,
        atol=1e-10
    )

    print("All standardization checks passed.")

    return scaler, X_scaled


def evaluate_kmeans(X_scaled):
    """Evaluate K-means for every K from 2 through 8."""

    results = []

    fitted_models = {}

    references = {
        2: (3728.2, 0.420),
        3: (2813.0, 0.346),
        4: (2193.9, 0.340),
        5: (1781.1, 0.343),
        6: (1502.5, 0.344),
        7: (1292.8, 0.364),
        8: (1191.4, 0.336)
    }

    print("\nK-MEANS CONFIGURATION")

    print("K range: 2 to 8")
    print("n_init: 10")
    print("random_state:", RANDOM_STATE)

    for k in range(2, 9):

        kmeans = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE
        )

        labels = kmeans.fit_predict(X_scaled)

        inertia = float(kmeans.inertia_)

        silhouette = float(
            silhouette_score(X_scaled, labels)
        )

        reference_inertia, reference_silhouette = references[k]

        inertia_difference_pct = (
            abs(inertia - reference_inertia)
            / reference_inertia
            * 100
        )

        silhouette_difference = abs(
            silhouette - reference_silhouette
        )

        results.append({
            "K": k,
            "inertia": inertia,
            "silhouette": silhouette,
            "reference_inertia": reference_inertia,
            "reference_silhouette": reference_silhouette,
            "inertia_difference_pct": inertia_difference_pct,
            "silhouette_difference": silhouette_difference,
            "inertia_check": (
                "PASS"
                if inertia_difference_pct <= 5
                else "FAIL"
            ),
            "silhouette_check": (
                "PASS"
                if silhouette_difference <= 0.03
                else "FAIL"
            )
        })

        fitted_models[k] = kmeans

        print(
            f"K={k}: "
            f"Inertia={inertia:.3f}, "
            f"Silhouette={silhouette:.3f}"
        )

    results_table = pd.DataFrame(results)

    print("\nK-MEANS EVALUATION TABLE")

    print(
        results_table[
            ["K", "inertia", "silhouette"]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    print("\nREFERENCE CHECKPOINT VERIFICATION")

    print(
        results_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    assert results_table["K"].tolist() == list(range(2, 9))

    return results_table, fitted_models


def analyze_elbow(results_table):
    """Measure the reduction in inertia between consecutive K values."""

    elbow_table = results_table[
        ["K", "inertia", "silhouette"]
    ].copy()

    elbow_table["inertia_reduction"] = (
        elbow_table["inertia"].shift(1)
        - elbow_table["inertia"]
    )

    elbow_table["reduction_pct"] = (
        elbow_table["inertia_reduction"]
        / elbow_table["inertia"].shift(1)
        * 100
    )

    print("\nELBOW ANALYSIS")

    print(
        elbow_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
            na_rep="N/A"
        )
    )

    best_silhouette = results_table.loc[
        results_table["silhouette"].idxmax()
    ]

    lowest_inertia = results_table.loc[
        results_table["inertia"].idxmin()
    ]

    print("\nCLUSTER QUALITY COMPARISON")

    print(
        "Highest silhouette K:",
        int(best_silhouette["K"])
    )

    print(
        f"Highest silhouette score: "
        f"{best_silhouette['silhouette']:.3f}"
    )

    print(
        "Lowest inertia K:",
        int(lowest_inertia["K"])
    )

    print(
        f"Lowest inertia: "
        f"{lowest_inertia['inertia']:.3f}"
    )

    print("\nELIGIBLE FINAL K VALUES")

    print(
        results_table.loc[
            results_table["K"].isin([3, 4, 5]),
            ["K", "inertia", "silhouette"]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    return elbow_table


def compare_candidate_segments(
    subscribers,
    fitted_models
):
    """Inspect candidate segment profiles for business interpretability."""

    print("\nBUSINESS INTERPRETABILITY COMPARISON")

    for k in [3, 4, 5]:

        temporary = subscribers.copy()

        temporary["segment_id"] = (
            fitted_models[k].labels_
        )

        profile = temporary.groupby(
            "segment_id"
        ).agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_weekly_hours=(
                "hours_watched_per_week",
                "mean"
            ),
            mean_monthly_recharge=(
                "monthly_recharge_inr",
                "mean"
            ),
            churn_rate=("churned", "mean")
        ).reset_index()

        profile["churn_rate_pct"] = (
            profile["churn_rate"] * 100
        )

        assert profile["size"].sum() == len(subscribers)

        print(f"\nCANDIDATE K={k}")

        print(
            profile.drop(columns="churn_rate").to_string(
                index=False,
                float_format=lambda value: f"{value:.3f}"
            )
        )

    print("\nChurn rates were calculated after clustering.")
    print("Churn labels were not used to fit any K-means model.")


def main():

    print("=" * 65)
    print("PART C1 - K-MEANS SUBSCRIBER CLUSTERING")
    print("=" * 65)

    subscribers = load_subscribers()

    scaler, X_scaled = standardize_features(
        subscribers
    )

    results_table, fitted_models = evaluate_kmeans(
        X_scaled
    )

    analyze_elbow(results_table)

    compare_candidate_segments(
        subscribers,
        fitted_models
    )

    all_inertia_pass = (
        results_table["inertia_check"] == "PASS"
    ).all()

    all_silhouette_pass = (
        results_table["silhouette_check"] == "PASS"
    ).all()

    print("\nFINAL C1 VERIFICATION")

    print(
        "All inertia reference checks:",
        "PASS" if all_inertia_pass else "FAIL"
    )

    print(
        "All silhouette reference checks:",
        "PASS" if all_silhouette_pass else "FAIL"
    )

    if all_inertia_pass and all_silhouette_pass:
        print("All numerical C1 reference checks passed.")
    else:
        print("Review differences from the reference values.")

    print("\nAll seven K-means configurations evaluated.")
    print("Only three legitimate clustering features used.")
    print("No subscriber records removed.")
    print("Final K will be confirmed using the evaluation results.")

    print("\nC1 numerical evaluation completed.")


if __name__ == "__main__":
    main()
