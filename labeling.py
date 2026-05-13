import glob
import re
from pathlib import Path

import pandas as pd

from utils import p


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


def load_answer_events(answer_dir, prefix="r4.2"):
    answer_dir = p(answer_dir)

    files = []

    for folder in [f"{prefix}-1", f"{prefix}-2", f"{prefix}-3"]:
        files.extend(glob.glob(str(answer_dir / folder / "*.csv")))

    files = sorted(files)

    if not files:
        print(f"[WARN] No answer files found under {answer_dir}/r4.2-*")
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


def create_labels_from_answers(df, answer_dir):
    print("Creating labels from answer files...")

    df = df.copy()
    df["user"] = df["user"].astype(str).str.upper()
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.floor("D")
    df["label"] = 0

    events = load_answer_events(answer_dir, prefix="r4.2")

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
