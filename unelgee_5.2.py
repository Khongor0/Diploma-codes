import glob
import re
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from feature_engineering import build_features, get_selected_features


# ==============================
# PATH ТОХИРГОО
# ==============================

MODEL_PATH = Path("/home/khongor/dataset/r4.2/rf1/outputs/rf_insider_model.pkl")

NEW_DATA_DIR = Path("/home/khongor/dataset/r5.2")

ANSWER_DIR = Path("/home/khongor/dataset/answers")

OUTPUT_DIR = Path("/home/khongor/dataset/r4.2/rf1/outputs")

ALL_OUTPUT_PATH = OUTPUT_DIR / "r5.2_prediction_vs_answer.csv"
INSIDER_OUTPUT_PATH = OUTPUT_DIR / "r5.2_detected_insiders.csv"
EVAL_OUTPUT_PATH = OUTPUT_DIR / "r5.2_evaluation_summary.txt"

TP_OUTPUT_PATH = OUTPUT_DIR / "r5.2_true_positive_insiders.csv"
FN_OUTPUT_PATH = OUTPUT_DIR / "r5.2_missed_insiders.csv"
FP_OUTPUT_PATH = OUTPUT_DIR / "r5.2_false_alarms.csv"

THRESHOLD = 0.4


# ==============================
# ANSWER FILE УНШИХ ХЭСЭГ
# ==============================

def infer_user_from_filename(file_path):
    name = Path(file_path).stem.upper()
    match = re.search(r"([A-Z]{3}\d{4})", name)

    if match:
        return match.group(1)

    return None


def read_answer_csv(path):
    rows = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            parts = line.split(",")

            if len(parts) < 5:
                continue

            rows.append({
                "type": parts[0].strip().lower(),
                "id": parts[1].strip(),
                "date": parts[2].strip(),
                "user": parts[3].strip().upper(),
                "pc": parts[4].strip(),
                "raw": line
            })

    return pd.DataFrame(rows)


def load_answer_events(answer_dir, prefix="r5.2"):
    answer_dir = Path(answer_dir)

    files = []

    for folder in [f"{prefix}-1", f"{prefix}-2", f"{prefix}-3"]:
        files.extend(glob.glob(str(answer_dir / folder / "*.csv")))

    files = sorted(files)

    if not files:
        print(f"[WARN] No answer files found under {answer_dir}/{prefix}-*")
        return pd.DataFrame(columns=["user", "day", "answer_file"])

    print(f"[INFO] Answer files found: {len(files)}")

    all_events = []

    for file_path in files:
        df = read_answer_csv(file_path)

        if df.empty:
            continue

        if "user" in df.columns:
            users = df["user"].astype(str).str.upper()
        else:
            user = infer_user_from_filename(file_path)

            if user is None:
                print(f"[WARN] User not found in filename: {file_path}")
                continue

            users = pd.Series([user] * len(df))

        days = pd.to_datetime(df["date"], errors="coerce").dt.floor("D")

        tmp = pd.DataFrame({
            "user": users.astype(str).str.upper(),
            "day": days,
            "answer_file": Path(file_path).name
        })

        tmp = tmp.dropna(subset=["user", "day"])
        all_events.append(tmp)

    if not all_events:
        print("[WARN] Answer files found, but no valid user-day events extracted.")
        return pd.DataFrame(columns=["user", "day", "answer_file"])

    events = pd.concat(all_events, ignore_index=True)
    events = events.drop_duplicates(subset=["user", "day"]).reset_index(drop=True)

    print("[INFO] Answer-based positive user-days:", len(events))
    print("[INFO] Answer users:", events["user"].nunique())

    return events


def create_labels_from_answers(df, answer_dir, prefix="r5.2"):
    print("Creating labels from answer files...")

    df = df.copy()

    df["user"] = df["user"].astype(str).str.upper()
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.floor("D")
    df["label"] = 0

    events = load_answer_events(answer_dir, prefix=prefix)

    if events.empty:
        print("[WARN] No answer events extracted. All labels remain 0.")
        return df, events

    events = events.copy()
    events["user"] = events["user"].astype(str).str.upper()
    events["day"] = pd.to_datetime(events["day"], errors="coerce").dt.floor("D")
    events["answer_label"] = 1

    df = df.merge(
        events[["user", "day", "answer_label"]],
        on=["user", "day"],
        how="left"
    )

    df.loc[df["answer_label"] == 1, "label"] = 1
    df = df.drop(columns=["answer_label"])

    print("Label distribution:")
    print(df["label"].value_counts())

    if df["label"].sum() == 0:
        print("[WARN] Answer events did not match any user-day feature rows.")
        print("[WARN] Check answer folders, dates, and user IDs.")

    return df, events


# ==============================
# PREDICTION VS ANSWER ТУЛГАЛТ
# ==============================

def compare_result(row):
    if row["label"] == 1 and row["predicted_label"] == 1:
        return "TP_zuv_olson_haldlaga"

    elif row["label"] == 1 and row["predicted_label"] == 0:
        return "FN_aldsan_haldlaga"

    elif row["label"] == 0 and row["predicted_label"] == 1:
        return "FP_buruu_sereglel"

    else:
        return "TN_zuv_normal"


# ==============================
# MAIN
# ==============================

def main():
    print("Loading trained model...")
    model = joblib.load(MODEL_PATH)

    print("Building features for external dataset...")
    df = build_features(NEW_DATA_DIR)

    print("Creating labels from r5.2 answer files...")
    df, events = create_labels_from_answers(df, ANSWER_DIR, prefix="r5.2")

    selected_features = get_selected_features()

    print("Checking selected feature columns...")
    missing_cols = [col for col in selected_features if col not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing feature columns: {missing_cols}")

    X = df[selected_features]
    y_true = df["label"]

    print("Predicting r5.2 using r4.2 trained model...")
    y_score = model.predict_proba(X)[:, 1]
    y_pred = (y_score >= THRESHOLD).astype(int)

    df["insider_score"] = y_score
    df["predicted_label"] = y_pred

    print("Comparing prediction with answer labels...")
    df["compare_result"] = df.apply(compare_result, axis=1)

    print("\n==============================")
    print("Prediction vs Answer Count")
    print("==============================")
    print(df["compare_result"].value_counts())

    print("\n==============================")
    print("Confusion Matrix")
    print("==============================")

    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    print("[[TN FP]")
    print(" [FN TP]]")

    tn, fp, fn, tp = cm.ravel()

    print("\nTN буюу зөв normal:", tn)
    print("FP буюу буруу сэрэмжлүүлэг:", fp)
    print("FN буюу алдсан халдлага:", fn)
    print("TP буюу зөв олсон халдлага:", tp)

    print("\n==============================")
    print("Classification Report")
    print("==============================")
    print(classification_report(y_true, y_pred, digits=4))

    if y_true.nunique() > 1:
        print("\n==============================")
        print("AUC Scores")
        print("==============================")
        print("ROC-AUC:", roc_auc_score(y_true, y_score))
        print("PR-AUC :", average_precision_score(y_true, y_score))
    else:
        print("[WARN] Only one class found in labels. ROC-AUC and PR-AUC cannot be calculated.")

    print("\n==============================")
    print("Correctly Detected Attacks / TP")
    print("==============================")
    tp_df = df[df["compare_result"] == "TP_zuv_olson_haldlaga"]

    print(
        tp_df[[
            "user",
            "day",
            "label",
            "predicted_label",
            "insider_score"
        ]]
        .sort_values("insider_score", ascending=False)
        .head(30)
    )

    print("\n==============================")
    print("Missed Attacks / FN")
    print("==============================")
    fn_df = df[df["compare_result"] == "FN_aldsan_haldlaga"]

    print(
        fn_df[[
            "user",
            "day",
            "label",
            "predicted_label",
            "insider_score"
        ]]
        .sort_values("insider_score", ascending=False)
        .head(30)
    )

    print("\n==============================")
    print("False Alarms / FP")
    print("==============================")
    fp_df = df[df["compare_result"] == "FP_buruu_sereglel"]

    print(
        fp_df[[
            "user",
            "day",
            "label",
            "predicted_label",
            "insider_score"
        ]]
        .sort_values("insider_score", ascending=False)
        .head(30)
    )

    print("\n==============================")
    print("Prediction Label Count")
    print("==============================")
    print(df["predicted_label"].value_counts())

    print("\n==============================")
    print("True Label Count")
    print("==============================")
    print(df["label"].value_counts())

    print("\n==============================")
    print("Insider Score Summary")
    print("==============================")
    print(df["insider_score"].describe())

    # ==============================
    # SAVE OUTPUT FILES
    # ==============================

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Бүх prediction + answer тулгалт
    df.to_csv(ALL_OUTPUT_PATH, index=False)

    # 2. Model insider гэж таамагласан бүх мөрүүд
    detected_insiders = df[df["predicted_label"] == 1].copy()
    detected_insiders = detected_insiders.sort_values(
        "insider_score",
        ascending=False
    )
    detected_insiders.to_csv(INSIDER_OUTPUT_PATH, index=False)

    # 3. Зөв олсон insider халдлагууд / TP
    tp_df = df[df["compare_result"] == "TP_zuv_olson_haldlaga"].copy()
    tp_df = tp_df.sort_values("insider_score", ascending=False)
    tp_df.to_csv(TP_OUTPUT_PATH, index=False)

    # 4. Алдсан insider халдлагууд / FN
    fn_df = df[df["compare_result"] == "FN_aldsan_haldlaga"].copy()
    fn_df = fn_df.sort_values("insider_score", ascending=False)
    fn_df.to_csv(FN_OUTPUT_PATH, index=False)

    # 5. Буруу сэрэмжлүүлэг / FP
    fp_df = df[df["compare_result"] == "FP_buruu_sereglel"].copy()
    fp_df = fp_df.sort_values("insider_score", ascending=False)
    fp_df.to_csv(FP_OUTPUT_PATH, index=False)

    # 6. Үнэлгээний тайлан хадгалах
    report_text = ""

    report_text += "====================================\n"
    report_text += "External Evaluation Summary\n"
    report_text += "====================================\n\n"

    report_text += "Model trained on : CERT r4.2\n"
    report_text += "Tested on        : CERT r5.2\n"
    report_text += f"Threshold        : {THRESHOLD}\n\n"

    report_text += "====================================\n"
    report_text += "Prediction vs Answer Count\n"
    report_text += "====================================\n"
    report_text += str(df["compare_result"].value_counts())
    report_text += "\n\n"

    report_text += "====================================\n"
    report_text += "Confusion Matrix\n"
    report_text += "====================================\n"
    report_text += str(cm)
    report_text += "\n\n"
    report_text += "[[TN FP]\n"
    report_text += " [FN TP]]\n\n"

    report_text += f"TN буюу зөв normal           : {tn}\n"
    report_text += f"FP буюу буруу сэрэмжлүүлэг  : {fp}\n"
    report_text += f"FN буюу алдсан халдлага     : {fn}\n"
    report_text += f"TP буюу зөв олсон халдлага  : {tp}\n\n"

    report_text += "====================================\n"
    report_text += "Classification Report\n"
    report_text += "====================================\n"
    report_text += classification_report(y_true, y_pred, digits=4)
    report_text += "\n\n"

    if y_true.nunique() > 1:
        roc_auc = roc_auc_score(y_true, y_score)
        pr_auc = average_precision_score(y_true, y_score)

        report_text += "====================================\n"
        report_text += "AUC Scores\n"
        report_text += "====================================\n"
        report_text += f"ROC-AUC : {roc_auc}\n"
        report_text += f"PR-AUC  : {pr_auc}\n\n"

    report_text += "====================================\n"
    report_text += "Prediction Label Count\n"
    report_text += "====================================\n"
    report_text += str(df["predicted_label"].value_counts())
    report_text += "\n\n"

    report_text += "====================================\n"
    report_text += "True Label Count\n"
    report_text += "====================================\n"
    report_text += str(df["label"].value_counts())
    report_text += "\n\n"

    report_text += "====================================\n"
    report_text += "Insider Score Summary\n"
    report_text += "====================================\n"
    report_text += str(df["insider_score"].describe())
    report_text += "\n\n"

    report_text += "====================================\n"
    report_text += "Saved Files\n"
    report_text += "====================================\n"
    report_text += f"All comparison        : {ALL_OUTPUT_PATH}\n"
    report_text += f"Detected insiders     : {INSIDER_OUTPUT_PATH}\n"
    report_text += f"True positives        : {TP_OUTPUT_PATH}\n"
    report_text += f"Missed insiders       : {FN_OUTPUT_PATH}\n"
    report_text += f"False alarms          : {FP_OUTPUT_PATH}\n"

    with open(EVAL_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print("\n==============================")
    print("Saved Output Files")
    print("==============================")
    print("All comparison       :", ALL_OUTPUT_PATH)
    print("Detected insiders    :", INSIDER_OUTPUT_PATH)
    print("True positive attacks:", TP_OUTPUT_PATH)
    print("Missed attacks       :", FN_OUTPUT_PATH)
    print("False alarms         :", FP_OUTPUT_PATH)
    print("Evaluation summary   :", EVAL_OUTPUT_PATH)


if __name__ == "__main__":
    main()
