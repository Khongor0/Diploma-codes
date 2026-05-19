import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

from utils import safe_auc


def time_based_split(df):
    """
    Dataset-ийг unique day дээр үндэслэж train / val / test гэж хуваана.
    Row quantile биш, өдөр дээр split хийх нь илүү зөв.
    """

    df = df.copy()
    df["day"] = np.asarray(df["day"], dtype="datetime64[ns]")
    df = df.sort_values("day").reset_index(drop=True)

    unique_days = np.array(sorted(df["day"].unique()))

    train_idx = int(len(unique_days) * 0.70)
    val_idx = int(len(unique_days) * 0.85)

    train_cut = unique_days[train_idx]
    val_cut = unique_days[val_idx]

    train_df = df[df["day"] <= train_cut].copy()
    val_df = df[(df["day"] > train_cut) & (df["day"] <= val_cut)].copy()
    test_df = df[df["day"] > val_cut].copy()

    print("Train max day:", train_df["day"].max())
    print("Val range:", val_df["day"].min(), "->", val_df["day"].max())
    print("Test min day:", test_df["day"].min())

    print("\nTrain label distribution:")
    print(train_df["label"].value_counts())

    print("\nValidation label distribution:")
    print(val_df["label"].value_counts())

    print("\nTest label distribution:")
    print(test_df["label"].value_counts())

    return train_df, val_df, test_df


def choose_threshold(y_true, y_score, target_recall=0.98):
    """
    Validation set дээр target_recall хүрэх threshold сонгоно.
    target_recall өндөр байх тусам insider-г алдах магадлал багасна.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    if len(np.unique(y_true)) < 2:
        print("[WARN] Validation set has one class only. threshold=0.5 used.")
        return 0.5

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)

    precisions = precisions[:-1]
    recalls = recalls[:-1]

    candidates = np.where(recalls >= target_recall)[0]

    if len(candidates) > 0:
        best_idx = candidates[np.argmax(precisions[candidates])]
    else:
        f1 = 2 * precisions * recalls / (precisions + recalls + 1e-9)
        best_idx = np.argmax(f1)

    threshold = float(thresholds[best_idx])

    print(f"Validation precision at threshold: {precisions[best_idx]:.4f}")
    print(f"Validation recall at threshold   : {recalls[best_idx]:.4f}")

    return threshold


def train_rf(X_train, y_train):
    """
    Insider class маш бага тул class_weight-ийг aggressive болгосон.
    max_depth=None тавьж жижиг insider pattern сурах боломж өгсөн.
    """

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight={0: 1, 1: 30},
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


def evaluate_thresholds(y_true, y_score):
    """
    Олон threshold дээр precision / recall / f1 харьцуулна.
    Энэ нь detection threshold сонгоход хамгийн хэрэгтэй.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    thresholds = [
        0.70, 0.60, 0.50, 0.40, 0.30,
        0.20, 0.15, 0.10, 0.07, 0.05, 0.03, 0.01
    ]

    print("\n=== Threshold Comparison ===")

    for th in thresholds:
        pred = (y_score >= th).astype(int)

        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)

        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())

        print(
            f"threshold={th:.2f} | "
            f"precision={precision:.4f} | "
            f"recall={recall:.4f} | "
            f"f1={f1:.4f} | "
            f"TP={tp:3d} | FP={fp:5d} | FN={fn:3d}"
        )


def evaluate_top_k(y_true, y_score, ks=(50, 100, 200, 500, 1000, 2000)):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    order = np.argsort(-y_score)
    y_sorted = y_true[order]

    total_pos = y_true.sum()

    print("\n=== Top-K Evaluation ===")

    for k in ks:
        k = min(k, len(y_sorted))
        top_k_pos = y_sorted[:k].sum()

        precision_at_k = top_k_pos / k if k > 0 else 0
        recall_at_k = top_k_pos / total_pos if total_pos > 0 else 0

        print(
            f"Top {k:4d}: "
            f"detected={int(top_k_pos):3d}, "
            f"precision@k={precision_at_k:.4f}, "
            f"recall@k={recall_at_k:.4f}"
        )


def evaluate_model(model, X_val, y_val, X_test, y_test):
    print("Selecting threshold...")

    val_proba = model.predict_proba(X_val)[:, 1]

    threshold = choose_threshold(
        y_val.values,
        val_proba,
        target_recall=0.98
    )

    val_roc = safe_auc(roc_auc_score, y_val, val_proba)
    val_pr = safe_auc(average_precision_score, y_val, val_proba)

    print("Validation ROC-AUC:", "not available" if val_roc is None else round(val_roc, 4))
    print("Validation PR-AUC :", "not available" if val_pr is None else round(val_pr, 4))
    print("Chosen threshold  :", round(float(threshold), 4))

    print("Testing...")

    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= threshold).astype(int)

    test_roc = safe_auc(roc_auc_score, y_test, test_proba)
    test_pr = safe_auc(average_precision_score, y_test, test_proba)

    report = classification_report(y_test, test_pred, digits=4, zero_division=0)
    cm = confusion_matrix(y_test, test_pred)

    print("Test ROC-AUC:", "not available" if test_roc is None else round(test_roc, 4))
    print("Test PR-AUC :", "not available" if test_pr is None else round(test_pr, 4))

    print("\n=== Classification Report ===")
    print(report)

    print("\n=== Confusion Matrix ===")
    print(cm)

    evaluate_thresholds(y_test.values, test_proba)
    evaluate_top_k(y_test.values, test_proba)

    results = {
        "threshold": float(threshold),
        "val_roc_auc": val_roc,
        "val_pr_auc": val_pr,
        "test_roc_auc": test_roc,
        "test_pr_auc": test_pr,
        "report": report,
        "confusion_matrix": cm
    }

    return results
