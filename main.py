import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from feature_engineering import build_features, get_selected_features
from labeling import create_labels_from_answers
from model import time_based_split, train_rf, evaluate_model
from utils import p


SCRIPT_DIR = Path(__file__).resolve().parent
R42_DIR = SCRIPT_DIR.parent

DEFAULT_DATA_DIR = R42_DIR
DEFAULT_ANSWER_DIR = "/home/khongor/dataset/answers"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"


def save_outputs(output_dir, model, features, results, answer_events):
    output_dir = p(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_dir / "rf_insider_model.pkl")
    joblib.dump(features, output_dir / "rf_features.pkl")

    with open(output_dir / "rf_meta.json", "w", encoding="utf-8") as f:
        json.dump({"threshold": results["threshold"]}, f, indent=2)

    answer_events.to_csv(output_dir / "r42_answer_label_events.csv", index=False)

    lines = []
    lines.append("CERT r4.2 Random Forest training with 19 selected features")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Answer event user-days: {len(answer_events)}")
    lines.append(f"Feature count: {len(features)}")
    lines.append("")
    lines.append("Selected features:")

    for feature in features:
        lines.append(f"- {feature}")

    lines.append("")
    lines.append(f"Threshold: {results['threshold']}")
    lines.append(f"Validation ROC-AUC: {results['val_roc_auc']}")
    lines.append(f"Validation PR-AUC : {results['val_pr_auc']}")
    lines.append(f"Test ROC-AUC: {results['test_roc_auc']}")
    lines.append(f"Test PR-AUC : {results['test_pr_auc']}")
    lines.append("")
    lines.append("Classification Report:")
    lines.append(results["report"])
    lines.append("")
    lines.append("Confusion Matrix:")
    lines.append(str(results["confusion_matrix"]))

    with open(output_dir / "r42_training_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\nSaved:")
    print(output_dir / "rf_insider_model.pkl")
    print(output_dir / "rf_features.pkl")
    print(output_dir / "rf_meta.json")
    print(output_dir / "r42_training_report.txt")
    print(output_dir / "r42_answer_label_events.csv")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help="Folder containing logon.csv, file.csv, email.csv, http.csv, device.csv"
    )

    parser.add_argument(
        "--answer-dir",
        default=str(DEFAULT_ANSWER_DIR),
        help="Folder containing r4.2-1, r4.2-2, r4.2-3 answer folders"
    )

    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Folder for saving model and reports"
    )

    args = parser.parse_args()

    print("Data directory   :", p(args.data_dir))
    print("Answer directory :", p(args.answer_dir))
    print("Output directory :", p(args.output_dir))

    print("\nStep 1: Building 19-feature user-day dataset...")
    df = build_features(args.data_dir)

    print("\nStep 2: Creating labels from answer files...")
    df, answer_events = create_labels_from_answers(df, args.answer_dir)

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    features = get_selected_features()
    features = [feature for feature in features if feature in df.columns]

    print("\nSelected feature count:", len(features))

    for feature in features:
        print("-", feature)

    print("\nStep 3: Splitting data by time...")
    train_df, val_df, test_df = time_based_split(df)

    X_train = train_df[features].replace([np.inf, -np.inf], 0).fillna(0)
    y_train = train_df["label"].astype(int)

    X_val = val_df[features].replace([np.inf, -np.inf], 0).fillna(0)
    y_val = val_df["label"].astype(int)

    X_test = test_df[features].replace([np.inf, -np.inf], 0).fillna(0)
    y_test = test_df["label"].astype(int)

    if y_train.nunique() < 2:
        raise RuntimeError(
            "Training split has only one class. Check whether answer labels matched r4.2 dates."
        )

    print("\nStep 4: Training Random Forest...")
    model = train_rf(X_train, y_train)

    print("\nStep 5: Evaluating Random Forest...")
    results = evaluate_model(model, X_val, y_val, X_test, y_test)

    print("\nStep 6: Saving outputs...")
    save_outputs(args.output_dir, model, features, results, answer_events)


if __name__ == "__main__":
    main()
