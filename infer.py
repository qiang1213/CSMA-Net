import argparse
from pathlib import Path

import yaml

from models.anomaly_model import HighwayAnomalyModel
from model_factory import build_model
from utils.video_utils import ensure_dir
from utils.visualization import save_candidate_visualizations


def parse_args():
    parser = argparse.ArgumentParser(description="Highway anomaly event detection inference.")
    parser.add_argument("--frame_dir", required=True, help="Directory containing extracted video frames")
    parser.add_argument("--output_dir", default="outputs/demo", help="Output directory")
    parser.add_argument("--config", default=None, help="Optional YAML config path")
    parser.add_argument("--checkpoint", default=None, help="Optional trained checkpoint path")
    parser.add_argument("--clip_model", default="openai/clip-vit-base-patch16", help="HuggingFace CLIP model name")
    parser.add_argument("--threshold", type=float, default=0.05, help="Global anomaly screening threshold")
    parser.add_argument("--batch_size", type=int, default=16, help="CLIP image encoding batch size")
    parser.add_argument("--device", default="auto", help="Runtime device: auto/cuda/cpu")
    parser.add_argument("--top_k", type=int, default=5, help="Number of local patches to track")
    return parser.parse_args()


def build_inference_model(args) -> HighwayAnomalyModel:
    if args.config:
        with open(args.config, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
        model = build_model(config)
    else:
        model = HighwayAnomalyModel(
            clip_model=args.clip_model,
            threshold=args.threshold,
            batch_size=args.batch_size,
            device=args.device,
            top_k=args.top_k,
        )
    if args.checkpoint:
        model.load_checkpoint(args.checkpoint, strict=False)
    model.eval()
    return model


def main():
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    vis_dir = ensure_dir(Path(output_dir) / "vis")
    model = build_inference_model(args)

    result_df, segment_df, event_df = model.predict(args.frame_dir)
    result_path = Path(output_dir) / "result.csv"
    segment_path = Path(output_dir) / "candidate_segments.csv"
    event_path = Path(output_dir) / "event_results.csv"
    result_df.to_csv(result_path, index=False, encoding="utf-8-sig")
    segment_df.to_csv(segment_path, index=False, encoding="utf-8-sig")
    event_df.to_csv(event_path, index=False, encoding="utf-8-sig")
    saved_count = save_candidate_visualizations(result_df, str(vis_dir))

    print(f"inference_done frames={len(result_df)}")
    print(f"candidate_frames={int(result_df['is_candidate'].sum())}")
    print(f"candidate_segments={len(segment_df)}")
    print(f"event_results={len(event_df)}")
    print(f"frame_results={result_path}")
    print(f"candidate_segments_path={segment_path}")
    print(f"event_results_path={event_path}")
    print(f"visualizations={saved_count} dir={vis_dir}")


if __name__ == "__main__":
    main()
