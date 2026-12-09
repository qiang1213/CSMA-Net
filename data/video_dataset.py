from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from torch.utils.data import Dataset


class VideoAnnotationDataset(Dataset):
    """CSV-backed dataset for video-level or segment-level weak labels."""

    REQUIRED_COLUMNS = {"video_id", "frame_dir", "label", "split"}

    def __init__(self, annotation_csv: str, split: Optional[str] = None):
        self.annotation_csv = Path(annotation_csv)
        if not self.annotation_csv.exists():
            raise FileNotFoundError(f"Annotation CSV not found: {self.annotation_csv}")
        df = pd.read_csv(self.annotation_csv)
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Annotation CSV missing required columns: {sorted(missing)}")
        if "start_frame" not in df.columns:
            df["start_frame"] = pd.NA
        if "end_frame" not in df.columns:
            df["end_frame"] = pd.NA
        df = df.drop_duplicates(
            ["video_id", "frame_dir", "label", "start_frame", "end_frame", "split"]
        ).copy()
        if split is not None:
            df = df[df["split"].astype(str) == split].copy()
        self.df = df.reset_index(drop=True)
        labels = sorted([label for label in self.df["label"].dropna().astype(str).unique() if label and label.lower() != "normal"])
        self.label_to_index = {label: index for index, label in enumerate(labels)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict:
        row = self.df.iloc[index].to_dict()
        label = str(row["label"])
        return {
            "video_id": str(row["video_id"]),
            "frame_dir": str(row["frame_dir"]),
            "label": label,
            "binary_label": 0.0 if label.lower() == "normal" else 1.0,
            "label_index": self.label_to_index.get(label),
            "start_frame": self._optional_int(row.get("start_frame")),
            "end_frame": self._optional_int(row.get("end_frame")),
        }

    @staticmethod
    def _optional_int(value):
        if pd.isna(value) or value == "":
            return None
        return int(value)
