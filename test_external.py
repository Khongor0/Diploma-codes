import joblib
import pandas as pd
from pathlib import Path

from feature_engineering import build_features, get_selected_features


MODEL_PATH = Path("/home/khongor/dataset/r4.2/rf1/outputs/rf_insider_model.pkl")

# Энд шинэ dataset-ийн замаа өгнө
NEW_DATA_DIR = Path("/home/khongor/dataset/r5.2")

OUTPUT_DIR = Path("/home/khongor/dataset/r4.2/rf1/outputs")

PREDICTIONS_PATH = OUTPUT_DIR / "external_predictions.csv"
INSIDER_USERS_PATH = OUTPUT_DIR / "external_insider_users.csv"
SUMMARY_PATH = OUTPUT_DIR / "external_prediction_summary.txt"


def main():
    print("Loading trained model...")
    model = joblib.load(MODEL_PATH)

    print("Building features for new dataset...")
    df = build_features(NEW_DATA_DIR)

    selected_features = get_selected_features()

    print("Checking feature columns...")
    missing_cols = [col for col in selected_features if col not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing feature columns: {missing_cols}")

    X = df[selected_features]

    print("Predicting insider risk scores...")
    df["insider_score"] = model.predict_proba(X)[:, 1]

    # Өмнөх threshold comparison дээр FN=0 гаргаж байсан threshold
    threshold = 0.40
    df["prediction"] = (df["insider_score"] >= threshold).astype(int)

    result = df[["user", "day", "insider_score", "prediction"]].copy()
    result = result.sort_values("insider_score", ascending=False)

    # Insider гэж танигдсан user-day мөрүүд
    flagged = result[result["prediction"] == 1].copy()

    total_user_days = len(result)
    total_users = result["user"].nunique()

    flagged_user_days = len(flagged)
    flagged_users = flagged["user"].nunique()

    normal_user_days = total_user_days - flagged_user_days

    print("\n=== External Dataset Prediction Summary ===")
    print(f"Total user-days                 : {total_user_days}")
    print(f"Total unique users              : {total_users}")
    print(f"Threshold used                  : {threshold}")
    print(f"Predicted insider user-days     : {flagged_user_days}")
    print(f"Predicted normal user-days      : {normal_user_days}")
    print(f"Unique users flagged as insider : {flagged_users}")

    if flagged_user_days > 0:
        print("\n=== Top 50 Suspicious User-Days ===")
        print(flagged.head(50).to_string(index=False))
    else:
        print("\nNo insider predictions found at this threshold.")

    # User бүрээр summary гаргах
    if flagged_user_days > 0:
        insider_users = (
            flagged
            .groupby("user")
            .agg(
                suspicious_days=("day", "count"),
                max_score=("insider_score", "max"),
                avg_score=("insider_score", "mean"),
                first_suspicious_day=("day", "min"),
                last_suspicious_day=("day", "max")
            )
            .reset_index()
            .sort_values(["max_score", "suspicious_days"], ascending=False)
        )
    else:
        insider_users = pd.DataFrame(
            columns=[
                "user",
                "suspicious_days",
                "max_score",
                "avg_score",
                "first_suspicious_day",
                "last_suspicious_day"
            ]
        )

    print("\n=== Users Flagged as Insider ===")
    if len(insider_users) > 0:
        print(insider_users.to_string(index=False))
    else:
        print("No users flagged as insider.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    result.to_csv(PREDICTIONS_PATH, index=False)
    insider_users.to_csv(INSIDER_USERS_PATH, index=False)

    with open(SUMMARY_PATH, "w") as f:
        f.write("External Dataset Prediction Summary\n")
        f.write("===================================\n\n")
        f.write(f"Dataset path                    : {NEW_DATA_DIR}\n")
        f.write(f"Model path                      : {MODEL_PATH}\n")
        f.write(f"Threshold used                  : {threshold}\n")
        f.write(f"Total user-days                 : {total_user_days}\n")
        f.write(f"Total unique users              : {total_users}\n")
        f.write(f"Predicted insider user-days     : {flagged_user_days}\n")
        f.write(f"Predicted normal user-days      : {normal_user_days}\n")
        f.write(f"Unique users flagged as insider : {flagged_users}\n\n")

        f.write("Users Flagged as Insider\n")
        f.write("========================\n\n")

        if len(insider_users) > 0:
            f.write(insider_users.to_string(index=False))
        else:
            f.write("No users flagged as insider.\n")

    print("\nSaved:")
    print(PREDICTIONS_PATH)
    print(INSIDER_USERS_PATH)
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
