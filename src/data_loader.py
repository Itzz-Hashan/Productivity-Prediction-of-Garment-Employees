# M1: load the raw data and clean it
from pathlib import Path
import pandas as pd
import yaml

# number of the dataset on the UCI website
UCI_DATASET_ID = 597


# use the CSV file if we have it, if not download it from UCI
def load_raw(raw_path: str) -> pd.DataFrame:
    path = Path(raw_path)

    if path.exists():
        print(f"Loading local file: {path}")
        return pd.read_csv(path)

    print("Downloading from UCI...")
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=UCI_DATASET_ID)
    # UCI gives the inputs and the answer in 2 tables, so join them
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# clean the data and keep only the sewing rows
def clean(df: pd.DataFrame, save_path: str, target_clip=(0.0, 1.2)) -> pd.DataFrame:
    # work on a copy, so the raw data does not change
    df = df.copy()

    print("Departments in the raw data:", df["department"].unique().tolist())
    # make the text columns tidy: no extra spaces, small letters
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip().str.lower()
    # "sweing" is a spelling mistake in the dataset
    df["department"] = df["department"].replace({"sweing": "sewing"})
    print("Departments after the fix:  ", df["department"].unique().tolist())

    # we plan sewing lines, so we do not need the finishing rows
    rows_before = len(df)
    df = df[df["department"] == "sewing"].reset_index(drop=True)
    print(f"Sewing rows kept: {len(df)} of {rows_before}")

    print("Missing values in all columns:", df.isna().sum().sum())
    # fill missing wip with the median of the same team
    missing_wip = df["wip"].isna().sum()
    print("Missing wip values:", missing_wip)
    if missing_wip > 0:
        team_median = df.groupby("team")["wip"].transform("median")
        df["wip"] = df["wip"].fillna(team_median)
        print("Missing wip values after filling:", df["wip"].isna().sum())

    # keep productivity between 0 and 1.2
    low, high = target_clip
    target = df["actual_productivity"]
    print("Productivity values above 1.0:", (target > 1.0).sum())
    print(f"Productivity values outside [{low}, {high}]:", ((target < low) | (target > high)).sum())
    df["actual_productivity"] = target.clip(low, high)

    # only check the duplicates, we do not delete them
    print("Duplicate rows:", df.duplicated().sum())
    print("Same team on the same date twice:", df.duplicated(subset=["date", "team"]).sum())
    print(df.describe().round(3).to_string())

    # save the clean table
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved: {path}")
    return df


# check that over_time is the total minutes of the whole team
def check_overtime_unit(df: pd.DataFrame) -> pd.Series:
    ot_per_worker = df["over_time"] / df["no_of_workers"]
    print("Overtime minutes per worker:")
    print(ot_per_worker.describe().round(1).to_string())
    print("Most common values:", ot_per_worker.round(0).value_counts().head(3).to_dict())

    # a normal worker does 0 to 4 hours of overtime, so 0 to 240 minutes
    normal = ot_per_worker.between(0, 240)
    print(f"Rows between 0 and 240 minutes: {normal.sum()} of {len(df)} ({normal.mean():.1%})")
    if not normal.all():
        print("Unusual rows (look at these):")
        unusual = df.loc[~normal, ["date", "team", "over_time", "no_of_workers"]]
        print(unusual.assign(ot_per_worker=ot_per_worker[~normal]).to_string(index=False))

    # if many rows are strange, our idea about the unit is wrong
    if normal.mean() < 0.95:
        raise ValueError("over_time does not look like total team minutes. Stop and check the data.")
    return ot_per_worker


if __name__ == "__main__":
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw = load_raw(cfg["data"]["raw_path"])
    sewing = clean(raw, "data/processed/sewing_clean.csv", cfg["data"]["target_clip"])
    check_overtime_unit(sewing)
