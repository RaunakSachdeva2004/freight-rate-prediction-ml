from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    split_id: str
    train_period: str
    val_period: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str


CHRONOLOGICAL_SPLITS: tuple[ChronologicalSplit, ...] = (
    ChronologicalSplit(
        split_id="sep_2025",
        train_period="Jan-Aug 2025",
        val_period="Sep 2025",
        train_start="2025-01-01",
        train_end="2025-08-31",
        val_start="2025-09-01",
        val_end="2025-09-30",
    ),
    ChronologicalSplit(
        split_id="oct_2025",
        train_period="Jan-Sep 2025",
        val_period="Oct 2025",
        train_start="2025-01-01",
        train_end="2025-09-30",
        val_start="2025-10-01",
        val_end="2025-10-31",
    ),
)


def split_chronological(
    df: pd.DataFrame, split: ChronologicalSplit
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return strictly chronological (train_df, val_df) without temporal leakage."""
    dates = pd.to_datetime(df["date"])
    if (dates >= pd.Timestamp("2025-11-01")).any():
        raise ValueError("Development split unexpectedly contains Nov-Dec 2025 dates.")

    train_mask = (dates >= pd.Timestamp(split.train_start)) & (dates <= pd.Timestamp(split.train_end))
    val_mask = (dates >= pd.Timestamp(split.val_start)) & (dates <= pd.Timestamp(split.val_end))

    train_df = df.loc[train_mask].copy().reset_index(drop=True)
    val_df = df.loc[val_mask].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError(f"Empty partition generated for split {split.split_id}.")

    max_train_dt = pd.to_datetime(train_df["date"]).max()
    min_val_dt = pd.to_datetime(val_df["date"]).min()
    if max_train_dt >= min_val_dt:
        raise AssertionError(
            f"Temporal leakage detected: max train date {max_train_dt} >= min val date {min_val_dt}"
        )

    if "load_id" in df.columns:
        overlap = set(train_df["load_id"]).intersection(set(val_df["load_id"]))
        if overlap:
            raise AssertionError(f"Overlapping load_ids between train and val: {len(overlap)}")

    return train_df, val_df
