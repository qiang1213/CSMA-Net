from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image


MOTION_TYPES = ["low_motion", "normal_motion", "high_motion", "unstable_motion", "opposite_motion_candidate"]


class OpticalFlowEncoder(nn.Module):
    """Pluggable motion encoder. Farneback is the default local backend."""

    def __init__(
        self,
        output_dim: int = 128,
        resize_hw=(224, 224),
        backend: str = "farneback",
        use_local_regions: bool = True,
        local_radius_ratio: float = 1.0 / 18.0,
        compensate_global_motion: bool = True,
        use_motion_regions: bool = True,
        motion_region_top_k: int = 5,
        motion_saliency_percentile: float = 90.0,
        motion_saliency_min_score: float = 0.45,
        motion_region_mode: str = "prefer_motion",
    ):
        super().__init__()
        self.output_dim = output_dim
        self.resize_hw = resize_hw
        self.backend = backend
        self.use_local_regions = bool(use_local_regions)
        self.local_radius_ratio = max(float(local_radius_ratio), 1e-4)
        self.compensate_global_motion = bool(compensate_global_motion)
        self.use_motion_regions = bool(use_motion_regions)
        self.motion_region_top_k = max(0, int(motion_region_top_k))
        self.motion_saliency_percentile = max(50.0, min(float(motion_saliency_percentile), 99.9))
        self.motion_saliency_min_score = max(0.0, min(float(motion_saliency_min_score), 1.0))
        self.motion_region_mode = str(motion_region_mode or "prefer_motion").strip().lower()
        self.projection = nn.Sequential(
            nn.Linear(8, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
        )

    def encode_segment(self, images: List[Image.Image], topk_positions: Optional[torch.Tensor] = None) -> Dict[str, object]:
        if self.backend not in {"farneback", "raft_local"}:
            raise ValueError(f"Unsupported optical-flow backend: {self.backend}")
        if self.backend == "raft_local":
            # Hook for later RAFT/GMFlow integration; keep experiments runnable by falling back locally.
            pass

        device = next(self.projection.parameters()).device
        if len(images) < 2:
            attributes = torch.zeros(1, 8, device=device)
            embedding = self.projection(attributes)
            top_k = int(topk_positions.shape[1]) if topk_positions is not None else 0
            return self._build_output(
                attributes.detach().cpu(),
                embedding,
                torch.zeros(1, 8),
                torch.zeros(len(images), 8),
                [],
                torch.zeros(0, top_k, 2),
            )

        gray_frames = [self._to_gray(image) for image in images]
        frame_features = []
        motion_region_positions = []
        patch_displacements = []
        for idx in range(len(gray_frames) - 1):
            flow = cv2.calcOpticalFlowFarneback(
                gray_frames[idx],
                gray_frames[idx + 1],
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
            positions = topk_positions[idx] if topk_positions is not None and idx < len(topk_positions) else None
            features, motion_positions = self._flow_to_features(flow, positions)
            frame_features.append(features)
            motion_region_positions.append(motion_positions)
            patch_displacements.append(
                self._sample_patch_displacements(flow, positions)
            )

        frame_flow_features = torch.tensor(np.stack(frame_features), dtype=torch.float32)
        frame_aligned_features = self._align_pair_features(frame_flow_features, len(images))
        attributes_cpu = frame_flow_features.mean(dim=0, keepdim=True)
        embedding = self.projection(attributes_cpu.to(device))
        return self._build_output(
            attributes_cpu,
            embedding,
            frame_flow_features,
            frame_aligned_features,
            motion_region_positions,
            self._stack_patch_displacements(patch_displacements),
        )

    def _sample_patch_displacements(
        self,
        flow: np.ndarray,
        positions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Sample normalized flow vectors at candidate Patch centers."""
        if positions is None:
            return torch.zeros(0, 2, dtype=torch.float32)
        adjusted = flow.copy()
        if self.compensate_global_motion:
            adjusted[..., 0] -= float(np.median(adjusted[..., 0]))
            adjusted[..., 1] -= float(np.median(adjusted[..., 1]))
        h, w = adjusted.shape[:2]
        sampled = []
        for x_norm, y_norm in positions.detach().cpu().tolist():
            x = int(round(np.clip(x_norm, 0.0, 1.0) * max(w - 1, 1)))
            y = int(round(np.clip(y_norm, 0.0, 1.0) * max(h - 1, 1)))
            dx, dy = adjusted[y, x]
            sampled.append(
                [
                    float(dx) / max(w - 1, 1),
                    float(dy) / max(h - 1, 1),
                ]
            )
        if not sampled:
            return torch.zeros(0, 2, dtype=torch.float32)
        return torch.tensor(sampled, dtype=torch.float32).clamp(-0.25, 0.25)

    @staticmethod
    def _stack_patch_displacements(displacements: List[torch.Tensor]) -> torch.Tensor:
        if not displacements:
            return torch.zeros(0, 0, 2, dtype=torch.float32)
        widths = {int(item.shape[0]) for item in displacements}
        if len(widths) != 1:
            raise ValueError("Patch displacement counts must be consistent across frames")
        return torch.stack(displacements, dim=0)

    @staticmethod
    def _align_pair_features(pair_features: torch.Tensor, num_frames: int) -> torch.Tensor:
        """Assign each frame a local motion descriptor from adjacent-frame flow."""
        if num_frames <= 1:
            return torch.zeros(max(num_frames, 1), 8, dtype=pair_features.dtype)
        return torch.cat([pair_features[:1], pair_features], dim=0)[:num_frames]

    def _to_gray(self, image: Image.Image) -> np.ndarray:
        array = np.array(image.convert("RGB"))
        array = cv2.resize(array, self.resize_hw[::-1])
        return cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)

    def _flow_to_features(self, flow: np.ndarray, positions: Optional[torch.Tensor]) -> tuple:
        if self.compensate_global_motion:
            flow = flow.copy()
            flow[..., 0] -= float(np.median(flow[..., 0]))
            flow[..., 1] -= float(np.median(flow[..., 1]))

        dx = flow[..., 0]
        dy = flow[..., 1]
        motion_positions = self._motion_salient_positions(dx, dy)
        semantic_mask = self._local_region_mask(dx.shape, positions) if self.use_local_regions else None
        motion_mask = (
            self._local_region_mask(dx.shape, motion_positions)
            if self.use_motion_regions and motion_positions is not None
            else None
        )
        mask = self._select_analysis_mask(semantic_mask, motion_mask)
        selected_dx, selected_dy = self._select_flow_values(dx, dy, mask)
        magnitude = np.sqrt(selected_dx * selected_dx + selected_dy * selected_dy)
        angle = np.arctan2(selected_dy, selected_dx)
        local_motion = float(np.mean(magnitude)) if magnitude.size else 0.0
        still_ratio = float(np.mean(magnitude < 0.35)) if magnitude.size else 1.0
        direction_consistency = self._direction_consistency(angle)
        features = np.array(
            [
                float(np.mean(magnitude)),
                float(np.max(magnitude)),
                float(np.std(magnitude)),
                float(np.mean(selected_dx)),
                float(np.mean(selected_dy)),
                direction_consistency,
                still_ratio,
                local_motion,
            ],
            dtype=np.float32,
        )
        return features, motion_positions

    def _local_region_mask(self, shape: tuple, positions: Optional[torch.Tensor]) -> Optional[np.ndarray]:
        if positions is None:
            return None
        h, w = shape
        mask = np.zeros((h, w), dtype=bool)
        radius = self._local_radius(h, w)
        for x_norm, y_norm in positions.detach().cpu().tolist():
            x = int(np.clip(x_norm, 0.0, 1.0) * (w - 1))
            y = int(np.clip(y_norm, 0.0, 1.0) * (h - 1))
            mask[
                max(0, y - radius) : min(h, y + radius + 1),
                max(0, x - radius) : min(w, x + radius + 1),
            ] = True
        return mask if bool(mask.any()) else None

    def _motion_salient_positions(self, dx: np.ndarray, dy: np.ndarray) -> Optional[torch.Tensor]:
        if not self.use_motion_regions or self.motion_region_top_k <= 0:
            return None

        magnitude = np.sqrt(dx * dx + dy * dy).astype(np.float32)
        saliency = self._motion_saliency_map(dx, dy, magnitude)
        if not np.isfinite(saliency).any():
            return None
        threshold = float(np.percentile(saliency, self.motion_saliency_percentile))
        if threshold < self.motion_saliency_min_score:
            return None

        h, w = saliency.shape
        suppression_radius = self._local_radius(h, w)
        candidates = np.argwhere(saliency >= threshold)
        if candidates.size == 0:
            return None
        candidate_scores = saliency[candidates[:, 0], candidates[:, 1]]
        order = np.argsort(candidate_scores)[::-1]
        selected = []
        for index in order:
            y, x = candidates[index]
            if any((x - sx) ** 2 + (y - sy) ** 2 <= suppression_radius**2 for sx, sy in selected):
                continue
            selected.append((int(x), int(y)))
            if len(selected) >= self.motion_region_top_k:
                break
        if not selected:
            return None
        denom_x = max(w - 1, 1)
        denom_y = max(h - 1, 1)
        normalized = [[x / denom_x, y / denom_y] for x, y in selected]
        return torch.tensor(normalized, dtype=torch.float32)

    @staticmethod
    def _motion_saliency_map(dx: np.ndarray, dy: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
        median_mag = float(np.median(magnitude))
        mad_mag = float(np.median(np.abs(magnitude - median_mag))) + 1e-6
        high_motion = np.clip((magnitude - median_mag) / (3.0 * mad_mag), 0.0, 1.0)

        mean_dx = float(np.mean(dx))
        mean_dy = float(np.mean(dy))
        dominant_norm = float(np.sqrt(mean_dx * mean_dx + mean_dy * mean_dy))
        if dominant_norm > 1e-4:
            cosine = (dx * mean_dx + dy * mean_dy) / ((magnitude + 1e-6) * dominant_norm)
            direction_outlier = np.clip((1.0 - cosine) * 0.5, 0.0, 1.0) * high_motion
        else:
            direction_outlier = np.zeros_like(high_motion)

        grad_x = cv2.Sobel(magnitude, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(magnitude, cv2.CV_32F, 0, 1, ksize=3)
        motion_boundary = np.sqrt(grad_x * grad_x + grad_y * grad_y)
        boundary_max = float(np.max(motion_boundary))
        if boundary_max > 1e-6:
            motion_boundary = motion_boundary / boundary_max

        saliency = 0.55 * high_motion + 0.25 * direction_outlier + 0.20 * motion_boundary
        return np.nan_to_num(saliency.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _merge_masks(*masks: Optional[np.ndarray]) -> Optional[np.ndarray]:
        merged = None
        for mask in masks:
            if mask is None or not bool(mask.any()):
                continue
            merged = mask.copy() if merged is None else (merged | mask)
        return merged

    def _select_analysis_mask(
        self,
        semantic_mask: Optional[np.ndarray],
        motion_mask: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if self.motion_region_mode in {"motion", "motion_only"}:
            return motion_mask if motion_mask is not None else semantic_mask
        if self.motion_region_mode in {"union", "semantic_motion_union"}:
            return self._merge_masks(semantic_mask, motion_mask)
        if self.motion_region_mode in {"semantic", "semantic_only"}:
            return semantic_mask
        return motion_mask if motion_mask is not None else semantic_mask

    def _local_radius(self, h: int, w: int) -> int:
        return max(int(round(min(h, w) * self.local_radius_ratio)), 3)

    @staticmethod
    def _select_flow_values(
        dx: np.ndarray,
        dy: np.ndarray,
        mask: Optional[np.ndarray],
    ) -> tuple:
        if mask is None or not bool(mask.any()):
            return dx.reshape(-1), dy.reshape(-1)
        return dx[mask], dy[mask]

    @staticmethod
    def _direction_consistency(angle: np.ndarray) -> float:
        if angle.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.cos(angle)) ** 2 + np.mean(np.sin(angle)) ** 2))

    def _build_output(
        self,
        attributes: torch.Tensor,
        embedding: torch.Tensor,
        frame_flow_features: torch.Tensor,
        frame_aligned_flow_features: torch.Tensor,
        motion_region_positions: Optional[List[Optional[torch.Tensor]]] = None,
        patch_displacements: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        motion_type, confidence = self._rule_motion_type(attributes.squeeze(0).cpu())
        return {
            "flow_embedding": embedding,
            "frame_flow_features": frame_flow_features,
            "frame_aligned_flow_features": frame_aligned_flow_features,
            "flow_attributes": attributes.cpu(),
            "motion_type": motion_type,
            "motion_confidence": confidence,
            "motion_region_positions": motion_region_positions or [],
            "patch_displacements": (
                patch_displacements
                if patch_displacements is not None
                else torch.zeros(0, 0, 2, dtype=torch.float32)
            ),
        }

    @staticmethod
    def _rule_motion_type(attributes: torch.Tensor):
        mean_mag = float(attributes[0].item())
        std_mag = float(attributes[2].item())
        mean_dy = float(attributes[4].item())
        still_ratio = float(attributes[6].item())
        if still_ratio > 0.75 or mean_mag < 0.25:
            return "low_motion", min(1.0, still_ratio)
        if std_mag > max(mean_mag * 1.5, 1.0):
            return "unstable_motion", min(1.0, std_mag / 5.0)
        if mean_dy < -0.4:
            return "opposite_motion_candidate", min(1.0, abs(mean_dy) / 3.0)
        if mean_mag > 2.5:
            return "high_motion", min(1.0, mean_mag / 8.0)
        return "normal_motion", 0.6
