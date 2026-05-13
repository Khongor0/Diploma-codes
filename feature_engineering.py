import re

import pandas as pd

from utils import add_day, p


def build_logon_features(data_dir):
    logon = pd.read_csv(data_dir / "logon.csv", usecols=["user", "date"])

    logon = add_day(logon, "date")
    logon["user"] = logon["user"].astype(str).str.upper()

    logon["hour"] = logon["date"].dt.hour
    logon["dayofweek"] = logon["date"].dt.dayofweek

    logon["after_hours"] = ((logon["hour"] < 6) | (logon["hour"] > 20)).astype(int)
    logon["weekend"] = (logon["dayofweek"] >= 5).astype(int)

    logon_day = logon.groupby(["user", "day"]).agg(
        logon_count=("hour", "count"),
        after_hours_ratio=("after_hours", "mean"),
        weekend_logon_ratio=("weekend", "mean")
    ).reset_index()

    return logon_day


def build_file_features(data_dir):
    file_df = pd.read_csv(
        data_dir / "file.csv",
        usecols=lambda c: c.lower() in ["user", "date", "filename", "activity"]
    )

    file_df.columns = [c.lower() for c in file_df.columns]

    file_df = add_day(file_df, "date")
    file_df["user"] = file_df["user"].astype(str).str.upper()

    file_day = file_df.groupby(["user", "day"]).size().rename("file_access").reset_index()

    if "filename" in file_df.columns:
        file_df["filename"] = file_df["filename"].astype(str)

        file_df["archive_file_ratio"] = file_df["filename"].str.contains(
            r"\.zip|\.rar|\.7z",
            case=False,
            regex=True,
            na=False
        ).astype(int)

        file_df["doc_file_ratio"] = file_df["filename"].str.contains(
            r"\.doc|\.docx|\.pdf|\.xls|\.xlsx|\.ppt|\.pptx|\.txt|\.csv",
            case=False,
            regex=True,
            na=False
        ).astype(int)
    else:
        file_df["archive_file_ratio"] = 0
        file_df["doc_file_ratio"] = 0

    if "activity" in file_df.columns:
        file_df["activity"] = file_df["activity"].astype(str).str.lower()

        file_df["file_write_ratio"] = file_df["activity"].str.contains(
            r"write|copy|delete",
            regex=True,
            na=False
        ).astype(int)
    else:
        file_df["file_write_ratio"] = 0

    file_ratios = file_df.groupby(["user", "day"]).agg(
        archive_file_ratio=("archive_file_ratio", "mean"),
        doc_file_ratio=("doc_file_ratio", "mean"),
        file_write_ratio=("file_write_ratio", "mean")
    ).reset_index()

    file_day = file_day.merge(file_ratios, on=["user", "day"], how="left")

    return file_day


def build_email_features(data_dir):
    email = pd.read_csv(
        data_dir / "email.csv",
        usecols=lambda c: c.lower() in ["user", "date", "to"]
    )

    email.columns = [c.lower() for c in email.columns]

    email = add_day(email, "date")
    email["user"] = email["user"].astype(str).str.upper()
    email["to"] = email["to"].astype(str)

    internal_domains = {"dtaa.com", "dtaa.local", "internal.local"}

    email["recipient_count"] = email["to"].str.count(";") + 1
    email["hour"] = email["date"].dt.hour
    email["after_hours_email"] = ((email["hour"] < 6) | (email["hour"] > 20)).astype(int)

    def extract_domains(to_value):
        parts = re.split(r"[;,]", str(to_value))
        domains = []

        for part in parts:
            part = part.strip().lower()
            if "@" in part:
                domains.append(part.split("@")[-1])

        return domains

    email["domains"] = email["to"].apply(extract_domains)

    email["external"] = email["domains"].apply(
        lambda domains: int(any(d not in internal_domains for d in domains))
    )

    def count_unique_external(series):
        external_domains = set()

        for domains in series:
            for domain in domains:
                if domain not in internal_domains:
                    external_domains.add(domain)

        return len(external_domains)

    email_day = email.groupby(["user", "day"]).agg(
        email_count=("to", "count"),
        external_email_ratio=("external", "mean"),
        avg_email_recipients=("recipient_count", "mean"),
        after_hours_email_ratio=("after_hours_email", "mean"),
        unique_external_domains=("domains", count_unique_external)
    ).reset_index()

    return email_day


def build_http_features(data_dir):
    http = pd.read_csv(
        data_dir / "http.csv",
        usecols=lambda c: c.lower() in ["user", "date", "url"]
    )

    http.columns = [c.lower() for c in http.columns]

    http = add_day(http, "date")
    http["user"] = http["user"].astype(str).str.upper()
    http["url"] = http["url"].astype(str)

    http["domain"] = (
        http["url"]
        .str.extract(r"https?://([^/]+)", expand=False)
        .fillna("unknown")
        .str.lower()
    )

    http["job_search_ratio"] = http["url"].str.contains(
        r"linkedin|indeed|monster|careerbuilder|glassdoor",
        case=False,
        regex=True,
        na=False
    ).astype(int)

    http["cloud_storage_ratio"] = http["url"].str.contains(
        r"dropbox|drive\.google|mega|box\.com|onedrive",
        case=False,
        regex=True,
        na=False
    ).astype(int)

    http_day = http.groupby(["user", "day"]).agg(
        web_activity=("url", "count"),
        unique_domain_count=("domain", "nunique"),
        cloud_storage_ratio=("cloud_storage_ratio", "mean"),
        job_search_ratio=("job_search_ratio", "mean")
    ).reset_index()

    return http_day


def build_device_features(data_dir):
    device = pd.read_csv(
        data_dir / "device.csv",
        usecols=lambda c: c.lower() in ["user", "date", "activity", "device"]
    )

    device.columns = [c.lower() for c in device.columns]

    device = add_day(device, "date")
    device["user"] = device["user"].astype(str).str.upper()

    if "activity" in device.columns:
        device["activity"] = device["activity"].astype(str).str.lower()

        device["device_connect_ratio"] = device["activity"].str.contains(
            r"connect|insert|attach",
            regex=True,
            na=False
        ).astype(int)
    else:
        device["device_connect_ratio"] = 0

    if "device" not in device.columns:
        device["device"] = "unknown"

    device_day = device.groupby(["user", "day"]).agg(
        device_usage=("user", "count"),
        device_connect_ratio=("device_connect_ratio", "mean"),
        unique_device_count=("device", "nunique")
    ).reset_index()

    return device_day


def get_base_features():
    return [
        "logon_count",
        "after_hours_ratio",
        "weekend_logon_ratio",

        "file_access",
        "archive_file_ratio",
        "doc_file_ratio",
        "file_write_ratio",

        "email_count",
        "external_email_ratio",
        "avg_email_recipients",
        "after_hours_email_ratio",
        "unique_external_domains",

        "web_activity",
        "unique_domain_count",
        "cloud_storage_ratio",
        "job_search_ratio",

        "device_usage",
        "device_connect_ratio",
        "unique_device_count"
    ]


def add_interaction_features(df):
    """
    Нэг behavior дангаараа сул байж болно.
    Харин file + device, external email + file гэх мэт хамт илэрвэл илүү сэжигтэй.
    """

    df = df.copy()

    df["after_hours_file_access"] = df["after_hours_ratio"] * df["file_access"]
    df["after_hours_email_count"] = df["after_hours_email_ratio"] * df["email_count"]

    df["device_file_interaction"] = df["device_usage"] * df["file_access"]
    df["device_write_interaction"] = df["device_usage"] * df["file_write_ratio"]

    df["external_email_file_interaction"] = df["external_email_ratio"] * df["file_access"]
    df["external_domain_email_interaction"] = df["unique_external_domains"] * df["email_count"]

    df["cloud_file_interaction"] = df["cloud_storage_ratio"] * df["file_access"]
    df["job_search_email_interaction"] = df["job_search_ratio"] * df["external_email_ratio"]

    df["suspicious_web_ratio"] = (
        df["cloud_storage_ratio"]
        + df["job_search_ratio"]
    )

    df["risk_combo_score"] = (
        df["after_hours_ratio"]
        + df["after_hours_email_ratio"]
        + df["external_email_ratio"]
        + df["cloud_storage_ratio"]
        + df["job_search_ratio"]
        + df["device_connect_ratio"]
        + df["file_write_ratio"]
    )

    df = df.replace([float("inf"), float("-inf")], 0)
    df = df.fillna(0)

    return df


def add_user_baseline_features(df, feature_cols):
    """
    User бүрийн өөрийн нийт behavior-той харьцуулсан z-score.
    Жишээ:
        file_access_user_zscore өндөр байвал тухайн user өмнөх ердийн file usage-аасаа их зөрсөн гэсэн үг.
    """

    df = df.sort_values(["user", "day"]).copy()

    for col in feature_cols:
        user_mean = df.groupby("user")[col].transform("mean")
        user_std = df.groupby("user")[col].transform("std")

        user_std = user_std.replace(0, 1).fillna(1)

        df[f"{col}_user_zscore"] = (df[col] - user_mean) / user_std

    df = df.replace([float("inf"), float("-inf")], 0)
    df = df.fillna(0)

    return df


def add_rolling_user_features(df, feature_cols, window=30):
    """
    Өмнөх 30 өдрийн behavior-той харьцуулж rolling anomaly feature үүсгэнэ.
    shift(1) ашиглаж байгаа учраас тухайн өдрийн мэдээлэл baseline-д орохгүй.
    """

    df = df.sort_values(["user", "day"]).copy()

    for col in feature_cols:
        rolling_mean = (
            df.groupby("user")[col]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=5).mean())
        )

        rolling_std = (
            df.groupby("user")[col]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=5).std())
        )

        rolling_std = rolling_std.replace(0, 1).fillna(1)

        df[f"{col}_rolling_mean_30"] = rolling_mean
        df[f"{col}_rolling_zscore_30"] = (df[col] - rolling_mean) / rolling_std

    df = df.replace([float("inf"), float("-inf")], 0)
    df = df.fillna(0)

    return df


def build_features(data_dir):
    data_dir = p(data_dir)

    print("Building logon features...")
    logon_day = build_logon_features(data_dir)

    print("Building file features...")
    file_day = build_file_features(data_dir)

    print("Building email features...")
    email_day = build_email_features(data_dir)

    print("Building HTTP features...")
    http_day = build_http_features(data_dir)

    print("Building device features...")
    device_day = build_device_features(data_dir)

    print("Merging features...")

    base = pd.concat(
        [
            logon_day[["user", "day"]],
            file_day[["user", "day"]],
            email_day[["user", "day"]],
            http_day[["user", "day"]],
            device_day[["user", "day"]]
        ],
        axis=0
    ).drop_duplicates().reset_index(drop=True)

    df = base.merge(logon_day, on=["user", "day"], how="left")
    df = df.merge(file_day, on=["user", "day"], how="left")
    df = df.merge(email_day, on=["user", "day"], how="left")
    df = df.merge(http_day, on=["user", "day"], how="left")
    df = df.merge(device_day, on=["user", "day"], how="left")

    df = df.fillna(0)

    base_feature_cols = get_base_features()

    print("Adding interaction features...")
    df = add_interaction_features(df)

    print("Adding user baseline features...")
    df = add_user_baseline_features(df, base_feature_cols)

    print("Adding rolling user features...")
    df = add_rolling_user_features(df, base_feature_cols, window=30)

    df = df.replace([float("inf"), float("-inf")], 0)
    df = df.fillna(0)

    return df


def get_selected_features():
    base_features = get_base_features()

    interaction_features = [
        "after_hours_file_access",
        "after_hours_email_count",
        "device_file_interaction",
        "device_write_interaction",
        "external_email_file_interaction",
        "external_domain_email_interaction",
        "cloud_file_interaction",
        "job_search_email_interaction",
        "suspicious_web_ratio",
        "risk_combo_score"
    ]

    user_zscore_features = [
        f"{col}_user_zscore"
        for col in base_features
    ]

    rolling_features = []

    for col in base_features:
        rolling_features.append(f"{col}_rolling_mean_30")
        rolling_features.append(f"{col}_rolling_zscore_30")

    return (
        base_features
        + interaction_features
        + user_zscore_features
        + rolling_features
    )
