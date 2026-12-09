from pathlib import Path
from typing import Optional

import cv2
import pandas as pd

from utils.video_utils import ensure_dir


def save_candidate_visualizations(result_df: pd.DataFrame, output_dir: str) -> int:
    """保存候选异常帧可视化图片，并绘制事件分数、光流运动类型和 Patch 位置。"""
    vis_dir = ensure_dir(output_dir)
    candidate_df = result_df[result_df["is_candidate"]].copy()
    saved_count = 0

    for _, row in candidate_df.iterrows():
        image = cv2.imread(row["image_path"])
        if image is None:
            continue

        frame_id = int(row["frame_id"])
        pred_class = str(row["pred_class"])
        anomaly_score = float(row["anomaly_score"])
        motion_type = str(row.get("motion_type", "unknown"))
        event_score = row.get("event_score", None)
        behavior_type = row.get("behavior_type", None)
        mean_motion = row.get("mean_motion", None)
        still_ratio = row.get("still_ratio", None)

        label_lines = [
            f"frame_id: {frame_id}",
            f"event_class: {pred_class}",
            f"anomaly_score: {anomaly_score:.4f}",
            f"motion_type: {motion_type}",
        ]
        if event_score is not None and not pd.isna(event_score):
            label_lines.append(f"event_score: {float(event_score):.4f}")
        if behavior_type is not None and not pd.isna(behavior_type):
            label_lines.append(f"behavior_type: {behavior_type}")
        if mean_motion is not None and not pd.isna(mean_motion):
            label_lines.append(f"mean_motion: {float(mean_motion):.4f}")
        if still_ratio is not None and not pd.isna(still_ratio):
            label_lines.append(f"still_ratio: {float(still_ratio):.4f}")

        _draw_label_box(image, label_lines)
        _draw_patch_points(image, row.get("top_patch_positions", None))

        output_name = f"{frame_id:06d}_score_{anomaly_score:.3f}.jpg"
        cv2.imwrite(str(Path(vis_dir) / output_name), image)
        saved_count += 1

    return saved_count


def _draw_label_box(image, label_lines):
    x, y = 12, 28
    line_height = 28
    box_width = 500
    box_height = line_height * len(label_lines) + 12
    cv2.rectangle(image, (0, 0), (box_width, box_height), (0, 0, 0), thickness=-1)
    for i, text in enumerate(label_lines):
        cv2.putText(image, text, (x, y + i * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2, cv2.LINE_AA)


def _draw_patch_points(image, positions: Optional[str]):
    if positions is None or pd.isna(positions):
        return
    height, width = image.shape[:2]
    for item in str(positions).split(";"):
        item = item.strip().replace("(", "").replace(")", "")
        if not item:
            continue
        try:
            x_str, y_str = item.split(",")
            x = int(float(x_str) * width)
            y = int(float(y_str) * height)
        except ValueError:
            continue
        cv2.circle(image, (x, y), 10, (0, 0, 255), thickness=2)
        cv2.drawMarker(image, (x, y), (0, 0, 255), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
