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

def profile_final_segments(subscribers, kmeans):
    """Profile and assign business names to the final clusters."""

    segmented = subscribers.copy()
    segmented["segment_id"] = kmeans.labels_

    profile = segmented.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_weekly_hours=("hours_watched_per_week", "mean"),
        mean_monthly_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    ).reset_index()

    profile["churn_rate_pct"] = profile["churn_rate"] * 100

    # Identify special segments using their actual profiles.
    premium_id = int(
        profile.loc[
            profile["mean_monthly_recharge"].idxmax(),
            "segment_id"
        ]
    )

    at_risk_id = int(
        profile.loc[
            profile["churn_rate"].idxmax(),
            "segment_id"
        ]
    )

    assert premium_id != at_risk_id

    remaining = profile.loc[
        ~profile["segment_id"].isin(
            [premium_id, at_risk_id]
        )
    ].sort_values("mean_monthly_recharge")

    budget_id = int(remaining.iloc[0]["segment_id"])
    established_id = int(remaining.iloc[1]["segment_id"])

    segment_names = {
        budget_id: "Budget",
        established_id: "Established",
        premium_id: "Premium",
        at_risk_id: "At-Risk"
    }

    recommended_actions = {
        "Budget": (
            "Recommend affordable channel packs "
            "suited to viewing habits."
        ),
        "Established": (
            "Encourage auto-renewal through "
            "a loyalty campaign."
        ),
        "Premium": (
            "Provide priority support to protect "
            "high-value relationships."
        ),
        "At-Risk": (
            "Conduct proactive onboarding "
            "and retention calls."
        )
    }

    profile["segment_name"] = (
        profile["segment_id"].map(segment_names)
    )

    profile["recommended_action"] = (
        profile["segment_name"].map(recommended_actions)
    )

    segmented["segment_name"] = (
        segmented["segment_id"].map(segment_names)
    )

    assert len(profile) == 4
    assert profile["size"].sum() == 2400
    assert segmented["segment_name"].notna().all()

    print("\nFINAL SEGMENT PROFILE")

    print(
        profile[[
            "segment_id",
            "segment_name",
            "size",
            "mean_tenure",
            "mean_weekly_hours",
            "mean_monthly_recharge",
            "churn_rate_pct"
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}"
        )
    )

    print("\nRECOMMENDED BUSINESS ACTIONS")

    for _, row in profile.iterrows():

        print(
            f"Segment {row['segment_id']} - "
            f"{row['segment_name']}: "
            f"{row['recommended_action']}"
        )

    print("\nSPECIAL SEGMENT IDENTIFICATION")

    print("Premium segment ID:", premium_id)
    print("At-Risk segment ID:", at_risk_id)

    print(
        "Premium has the highest mean monthly recharge."
    )

    print(
        "At-Risk has the highest observed churn rate."
    )

    print(
        "Cluster IDs are arbitrary labels "
        "and have no inherent order."
    )

    print(
        "Churn labels were used only for profiling, "
        "not for clustering."
    )

    return segmented, profile, segment_names


def assign_new_subscriber(scaler, kmeans, segment_names):
    """Manually assign a subscriber using Euclidean distance."""

    print("\n" + "-" * 65)
    print("NEW SUBSCRIBER MANUAL ASSIGNMENT")
    print("-" * 65)

    new_subscriber = pd.DataFrame(
        [[4, 15, 520]],
        columns=CLUSTER_FEATURES
    )

    print("\nNEW SUBSCRIBER INPUT")

    print(new_subscriber.to_string(index=False))

    raw_values = new_subscriber.iloc[0].to_numpy(
        dtype=float
    )

    # Manual standardization using fitted statistics.
    manual_scaled = (
        raw_values - scaler.mean_
    ) / scaler.scale_

    print("\nMANUAL STANDARDIZATION")

    print("Formula: z = (x - mean) / standard deviation")

    for i, feature in enumerate(CLUSTER_FEATURES):

        print(
            f"{feature}: "
            f"({raw_values[i]:.6f} - "
            f"{scaler.mean_[i]:.6f}) / "
            f"{scaler.scale_[i]:.6f} = "
            f"{manual_scaled[i]:.9f}"
        )

    sklearn_scaled = scaler.transform(
        new_subscriber
    )

    assert np.allclose(
        manual_scaled,
        sklearn_scaled[0],
        rtol=0,
        atol=1e-12
    )

    print(
        "\nManual scaling agrees with scaler.transform: PASS"
    )

    # Extract fitted centroids in standardized feature space.
    centroids = kmeans.cluster_centers_

    centroid_table = pd.DataFrame(
        centroids,
        columns=CLUSTER_FEATURES
    )

    centroid_table.insert(
        0,
        "segment_id",
        range(len(centroids))
    )

    centroid_table["segment_name"] = (
        centroid_table["segment_id"].map(segment_names)
    )

    print("\nSTANDARDIZED CLUSTER CENTROIDS")

    print(
        centroid_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.9f}"
        )
    )

    original_centroids = pd.DataFrame(
        scaler.inverse_transform(centroids),
        columns=CLUSTER_FEATURES
    )

    original_centroids.insert(
        0,
        "segment_id",
        range(len(centroids))
    )

    print("\nCENTROIDS IN ORIGINAL FEATURE UNITS")

    print(
        original_centroids.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    # Manual distance calculation for each centroid.
    distance_results = []

    print("\nMANUAL EUCLIDEAN DISTANCE CALCULATIONS")

    for segment_id, centroid in enumerate(centroids):

        differences = manual_scaled - centroid

        squared_differences = differences ** 2

        squared_sum = float(
            np.sum(squared_differences)
        )

        distance = float(np.sqrt(squared_sum))

        print(
            f"\nSegment {segment_id} "
            f"({segment_names[segment_id]})"
        )

        print(
            f"d = sqrt("
            f"({manual_scaled[0]:.9f} - "
            f"({centroid[0]:.9f}))^2 + "
            f"({manual_scaled[1]:.9f} - "
            f"({centroid[1]:.9f}))^2 + "
            f"({manual_scaled[2]:.9f} - "
            f"({centroid[2]:.9f}))^2)"
        )

        print(
            f"Squared differences: "
            f"{squared_differences[0]:.9f}, "
            f"{squared_differences[1]:.9f}, "
            f"{squared_differences[2]:.9f}"
        )

        print(f"Sum of squares: {squared_sum:.9f}")
        print(f"Euclidean distance: {distance:.9f}")

        distance_results.append({
            "segment_id": segment_id,
            "segment_name": segment_names[segment_id],
            "tenure_squared_difference": squared_differences[0],
            "hours_squared_difference": squared_differences[1],
            "recharge_squared_difference": squared_differences[2],
            "sum_of_squares": squared_sum,
            "distance": distance
        })

    distance_table = pd.DataFrame(
        distance_results
    ).sort_values(
        "distance"
    ).reset_index(drop=True)

    print("\nDISTANCE COMPARISON")

    print(
        distance_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.9f}"
        )
    )

    manual_segment_id = int(
        distance_table.iloc[0]["segment_id"]
    )

    nearest_distance = float(
        distance_table.iloc[0]["distance"]
    )

    second_nearest_distance = float(
        distance_table.iloc[1]["distance"]
    )

    predicted_segment_id = int(
        kmeans.predict(sklearn_scaled)[0]
    )

    print("\nASSIGNMENT VERIFICATION")

    print("Manual segment ID:", manual_segment_id)

    print(
        "Manual segment name:",
        segment_names[manual_segment_id]
    )

    print(f"Nearest distance: {nearest_distance:.9f}")

    print(
        f"Second-nearest distance: "
        f"{second_nearest_distance:.9f}"
    )

    print(
        "KMeans predicted segment ID:",
        predicted_segment_id
    )

    print(
        "KMeans predicted segment name:",
        segment_names[predicted_segment_id]
    )

    assert manual_segment_id == predicted_segment_id

    print("Manual assignment agrees with predict: PASS")

    print("\nREFERENCE COMPARISON")
    print("Expected nearest segment: At-Risk")
    print("Expected nearest distance: approximately 0.15")
    print("Expected second-nearest distance: approximately 1.7")

    print(
        "Actual nearest segment:",
        segment_names[manual_segment_id]
    )

    print(
        f"Actual nearest distance: "
        f"{nearest_distance:.6f}"
    )

    print(
        f"Actual second-nearest distance: "
        f"{second_nearest_distance:.6f}"
    )

    return distance_table


def save_segments(segmented):
    """Save and verify the subscriber segmentation file."""

    output_dir = ROOT / "outputs"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    segments_path = output_dir / "segments.csv"

    required_columns = [
        "subscriber_id",
        "segment_id",
        "segment_name"
    ]

    segments = segmented[required_columns].copy()

    assert len(segments) == 2400
    assert segments["subscriber_id"].is_unique
    assert segments.isna().sum().sum() == 0
    assert segments["segment_id"].nunique() == 4
    assert segments["segment_name"].nunique() == 4

    segments.to_csv(
        segments_path,
        index=False
    )

    # Reload the CSV to verify the generated file.
    saved_segments = pd.read_csv(segments_path)

    assert saved_segments.columns.tolist() == required_columns

    assert len(saved_segments) == 2400

    assert saved_segments["subscriber_id"].is_unique

    assert saved_segments.isna().sum().sum() == 0

    assert saved_segments["segment_id"].nunique() == 4

    assert saved_segments["segment_name"].nunique() == 4

    assert set(saved_segments["subscriber_id"]) == set(
        segmented["subscriber_id"]
    )

    pd.testing.assert_frame_equal(
        segments.reset_index(drop=True),
        saved_segments.reset_index(drop=True),
        check_dtype=False
    )

    print("\nSEGMENT FILE VERIFICATION")

    print("Saved file: outputs/segments.csv")
    print("Rows:", len(saved_segments))

    print(
        "Columns:",
        ", ".join(saved_segments.columns)
    )

    print(
        "Unique subscriber IDs:",
        saved_segments["subscriber_id"].nunique()
    )

    print(
        "Missing values:",
        saved_segments.isna().sum().sum()
    )

    print(
        "Number of segments:",
        saved_segments["segment_id"].nunique()
    )

    print("\nSAVED SEGMENT DISTRIBUTION")

    print(
        saved_segments.groupby(
            ["segment_id", "segment_name"]
        ).size().rename("size").to_string()
    )

    print("\nFIRST FIVE SAVED SEGMENT RECORDS")

    print(
        saved_segments.head().to_string(index=False)
    )

    print("\nAll segment file verification checks passed.")

    return saved_segments


def run_final_segmentation(subscribers, scaler, fitted_models):
    """Complete C2 using the selected four-cluster model."""

    print("\n" + "=" * 65)
    print("PART C2 - PROFILE, NAME AND ASSIGN")
    print("=" * 65)

    final_k = 4

    kmeans = fitted_models[final_k]

    print("\nSelected K:", final_k)

    segmented, profile, segment_names = (
        profile_final_segments(
            subscribers,
            kmeans
        )
    )

    assign_new_subscriber(
        scaler,
        kmeans,
        segment_names
    )

    save_segments(segmented)

    print("\nFINAL C2 VERIFICATION")
    print("Four subscriber segments profiled.")
    print("Business names and actions assigned.")
    print("Premium and At-Risk segments identified.")
    print("Manual subscriber assignment verified.")
    print("All 2400 subscribers saved.")
    print("All C2 verification checks passed.")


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
    print("Final selected K: 4")

    print("\nC1 numerical evaluation completed.")

    # C2 - Final profiling, assignment and CSV generation
    run_final_segmentation(
        subscribers,
        scaler,
        fitted_models
    )


if __name__ == "__main__":
    main()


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
