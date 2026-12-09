from collections import Counter
from typing import Dict, List

import pandas as pd
import torch


class GlobalScreening:
    """Global CLIP image-text screening and candidate segment merging."""

    def __init__(
        self,
        class_names: List[str],
        threshold: float = 0.05,
        min_segment_length: int = 1,
        merge_gap: int = 0,
    ):
        if "normal" not in class_names:
            raise ValueError("class_names must include the normal class")
        self.class_names = class_names
        self.threshold = threshold
        self.min_segment_length = max(1, int(min_segment_length))
        self.merge_gap = max(0, int(merge_gap))
        self.normal_index = class_names.index("normal")
        self.abnormal_indices = [i for i, name in enumerate(class_names) if name != "normal"]

    def compute_scores(self, image_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        return image_embeddings @ text_embeddings.T

    def build_frame_results(self, frame_records: List[Dict], similarity: torch.Tensor) -> pd.DataFrame:
        rows = []
        similarity = similarity.cpu()
        for idx, record in enumerate(frame_records):
            scores = similarity[idx]
            normal_score = float(scores[self.normal_index].item())
            abnormal_scores = scores[self.abnormal_indices]
            max_abnormal_value, max_abnormal_offset = torch.max(abnormal_scores, dim=0)
            pred_class_index = self.abnormal_indices[int(max_abnormal_offset.item())]
            raw_pred_class = self.class_names[pred_class_index]
            anomaly_score = float(max_abnormal_value.item() - normal_score)
            is_candidate = anomaly_score >= self.threshold
            pred_class = raw_pred_class if is_candidate else "normal"
            rows.append(
                {
                    "frame_id": int(record["frame_id"]),
                    "image_path": record["image_path"],
                    "pred_class": pred_class,
                    "raw_pred_class": raw_pred_class,
                    "normal_score": normal_score,
                    "anomaly_score": anomaly_score,
                    "is_candidate": bool(is_candidate),
                }
            )
        return pd.DataFrame(rows)

    def merge_candidate_segments(self, result_df: pd.DataFrame) -> pd.DataFrame:
        segments: List[Dict] = []
        candidate_df = result_df[result_df["is_candidate"]].copy()
        if candidate_df.empty:
            return self._empty_segments()

        current_rows = []
        previous_frame = None
        for _, row in candidate_df.iterrows():
            frame_id = int(row["frame_id"])
            if previous_frame is None or frame_id <= previous_frame + self.merge_gap + 1:
                current_rows.append(row)
            else:
                self._append_segment(segments, current_rows)
                current_rows = [row]
            previous_frame = frame_id

        if current_rows:
            self._append_segment(segments, current_rows)

        return pd.DataFrame(segments) if segments else self._empty_segments()

    def _append_segment(self, segments: List[Dict], rows: List[pd.Series]):
        duration = int(rows[-1]["frame_id"]) - int(rows[0]["frame_id"]) + 1
        if duration >= self.min_segment_length:
            segments.append(self._summarize_segment(len(segments), rows))

    @staticmethod
    def _empty_segments() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "segment_id",
                "start_frame",
                "end_frame",
                "length",
                "pred_class",
                "max_anomaly_score",
                "mean_anomaly_score",
            ]
        )

    @staticmethod
    def _summarize_segment(segment_id: int, rows: List[pd.Series]) -> Dict:
        frame_ids = [int(row["frame_id"]) for row in rows]
        score_key = "segment_score" if "segment_score" in rows[0].index else "anomaly_score"
        scores = [float(row[score_key]) for row in rows]
        class_counter = Counter([row["pred_class"] for row in rows])
        return {
            "segment_id": segment_id,
            "start_frame": min(frame_ids),
            "end_frame": max(frame_ids),
            "length": max(frame_ids) - min(frame_ids) + 1,
            "pred_class": class_counter.most_common(1)[0][0],
            "max_anomaly_score": max(scores),
            "mean_anomaly_score": sum(scores) / len(scores),
        }
