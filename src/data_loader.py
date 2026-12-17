"""
M1: Data loader & cleaner

What it does:
    Load the UCI garment CSV, fix spelling in 'department', keep only the sewing rows,
    check missing values and the overtime unit, and save a clean table.

Input:  data/raw/garments_worker_productivity.csv (or download with ucimlrepo)
Output: data/processed/sewing_clean.csv (a clean pandas DataFrame)

Run it:  python -m src.data_loader
"""
from pathlib import Path
import pandas as pd
import yaml

UCI_DATASET_ID = 597  # the dataset number on the UCI website


def load_raw(raw_path: str) -> pd.DataFrame:
    """Load the data. Use the local file if it exists, else download it."""
    path = Path(raw_path)

    if path.exists():
        print(f"Loading local file: {path}")
        return pd.read_csv(path)

    print("Downloading from UCI...")
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=UCI_DATASET_ID)
    # UCI gives inputs and answer separately, so we join them side by side
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)  # save a copy for next time
    return df


def clean(df: pd.DataFrame, save_path: str, target_clip=(0.0, 1.2)) -> pd.DataFrame:
    """Clean the raw data (guide Section 6.3), save it, and return the sewing rows."""
    df = df.copy()  # work on a copy, so the raw table does not change

    # Step 1: make all text columns tidy (no extra spaces, all lowercase)
    print("Departments in the raw data:", df["department"].unique().tolist())
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip().str.lower()
    df["department"] = df["department"].replace({"sweing": "sewing"})  # spelling mistake in the data
    print("Departments after the fix:  ", df["department"].unique().tolist())

    # Step 2: keep only sewing rows, because our project plans sewing lines
    rows_before = len(df)
    df = df[df["department"] == "sewing"].reset_index(drop=True)
    print(f"Sewing rows kept: {len(df)} of {rows_before}")

    # Step 3: check missing values. Fill wip with the median of the same team, if needed
    print("Missing values in all columns:", df.isna().sum().sum())
    missing_wip = df["wip"].isna().sum()
    print("Missing wip values:", missing_wip)
    if missing_wip > 0:
        team_median = df.groupby("team")["wip"].transform("median")
        df["wip"] = df["wip"].fillna(team_median)
        print("Missing wip values after filling:", df["wip"].isna().sum())

    # Step 4: limit the target. Count first, because clipping can change the values
    low, high = target_clip
    target = df["actual_productivity"]
    print("Productivity values above 1.0:", (target > 1.0).sum())
    print(f"Productivity values outside [{low}, {high}]:", ((target < low) | (target > high)).sum())
    df["actual_productivity"] = target.clip(low, high)

    # Step 5: check duplicates (we only report them) and print the statistics
    print("Duplicate rows:", df.duplicated().sum())
    print("Same team on the same date twice:", df.duplicated(subset=["date", "team"]).sum())
    print(df.describe().round(3).to_string())

    # Step 6: save the clean table
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved: {path}")
    return df


def check_overtime_unit(df: pd.DataFrame) -> pd.Series:
    """Check that over_time is the total minutes of the whole team (guide Section 6.4)."""
    ot_per_worker = df["over_time"] / df["no_of_workers"]
    print("Overtime minutes per worker:")
    print(ot_per_worker.describe().round(1).to_string())
    print("Most common values:", ot_per_worker.round(0).value_counts().head(3).to_dict())

    # If the unit is right, almost every row is between 0 and 240 minutes (0 to 4 hours)
    normal = ot_per_worker.between(0, 240)
    print(f"Rows between 0 and 240 minutes: {normal.sum()} of {len(df)} ({normal.mean():.1%})")
    if not normal.all():
        print("Unusual rows (look at these):")
        unusual = df.loc[~normal, ["date", "team", "over_time", "no_of_workers"]]
        print(unusual.assign(ot_per_worker=ot_per_worker[~normal]).to_string(index=False))

    # A few strange rows are OK. Many strange rows mean our idea about the unit is wrong
    if normal.mean() < 0.95:
        raise ValueError("over_time does not look like total team minutes. Stop and check the data.")
    return ot_per_worker


if __name__ == "__main__":
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw = load_raw(cfg["data"]["raw_path"])
    sewing = clean(raw, "data/processed/sewing_clean.csv", cfg["data"]["target_clip"])
    check_overtime_unit(sewing)
