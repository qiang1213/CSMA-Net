from typing import Dict, Tuple

import torch
import torch.nn.functional as F


class PatchTracker:
    """基于 Patch 语义相似度和网格位置的轻量轨迹生成器。"""

    def __init__(
        self,
        similarity_weight: float = 0.7,
        position_weight: float = 0.3,
        flow_prior_weight: float = 0.0,
        one_to_one: bool = False,
    ):
        self.similarity_weight = similarity_weight
        self.position_weight = position_weight
        self.flow_prior_weight = max(0.0, min(float(flow_prior_weight), 1.0))
        self.one_to_one = bool(one_to_one)

    def __call__(
        self,
        patch_features: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_positions: torch.Tensor,
        flow_displacements: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        return self.forward(
            patch_features,
            topk_indices,
            topk_positions,
            flow_displacements=flow_displacements,
        )

    def forward(
        self,
        patch_features: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_positions: torch.Tensor,
        flow_displacements: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """将候选片段内每帧 Top-K Patch 连接成 K 条近似轨迹。"""
        time_steps, top_k = topk_indices.shape
        feature_dim = patch_features.shape[-1]
        track_features = torch.zeros(top_k, time_steps, feature_dim, dtype=patch_features.dtype)
        track_positions = torch.zeros(top_k, time_steps, 2, dtype=topk_positions.dtype)
        valid_mask = torch.ones(top_k, time_steps, dtype=torch.bool)

        first_indices = topk_indices[0]
        track_features[:, 0] = patch_features[0, first_indices]
        track_positions[:, 0] = topk_positions[0]
        previous_candidate_slots = torch.arange(top_k, dtype=torch.long)

        if flow_displacements is not None:
            expected_shape = (max(time_steps - 1, 0), top_k, 2)
            if tuple(flow_displacements.shape) != expected_shape:
                raise ValueError(
                    "flow_displacements must have shape "
                    f"{expected_shape}, got {tuple(flow_displacements.shape)}"
                )
            flow_displacements = flow_displacements.to(
                dtype=topk_positions.dtype,
                device=topk_positions.device,
            )

        for t in range(1, time_steps):
            candidate_indices = topk_indices[t]
            candidate_features = patch_features[t, candidate_indices]
            candidate_positions = topk_positions[t]
            previous_features = F.normalize(track_features[:, t - 1], dim=-1)
            normalized_candidates = F.normalize(candidate_features, dim=-1)
            semantic_similarity = previous_features @ normalized_candidates.T
            previous_positions = track_positions[:, t - 1]
            position_distance = torch.cdist(previous_positions, candidate_positions)
            if flow_displacements is not None and self.flow_prior_weight > 0:
                displacement = flow_displacements[t - 1, previous_candidate_slots]
                predicted_positions = (previous_positions + displacement).clamp(0.0, 1.0)
                flow_guided_distance = torch.cdist(predicted_positions, candidate_positions)
                position_distance = (
                    (1.0 - self.flow_prior_weight) * position_distance
                    + self.flow_prior_weight * flow_guided_distance
                )
            matching_score = self.similarity_weight * semantic_similarity - self.position_weight * position_distance
            if self.one_to_one:
                assigned = self._greedy_one_to_one_assignment(matching_score)
            else:
                assigned = torch.argmax(matching_score, dim=-1)
            track_features[:, t] = candidate_features[assigned]
            track_positions[:, t] = candidate_positions[assigned]
            previous_candidate_slots = assigned

        return {
            "track_features": track_features,
            "track_positions": track_positions,
            "track_valid_mask": valid_mask,
        }

    @staticmethod
    def _greedy_one_to_one_assignment(matching_score: torch.Tensor) -> torch.Tensor:
        """Assign every track a distinct candidate without requiring SciPy."""
        track_count, candidate_count = matching_score.shape
        if track_count != candidate_count:
            raise ValueError("PatchTracker expects the same number of tracks and candidates")
        assignment = torch.full(
            (track_count,),
            -1,
            dtype=torch.long,
            device=matching_score.device,
        )
        used_tracks = torch.zeros(track_count, dtype=torch.bool, device=matching_score.device)
        used_candidates = torch.zeros(candidate_count, dtype=torch.bool, device=matching_score.device)
        for flat_index in torch.argsort(matching_score.flatten(), descending=True):
            track_index = int(
                torch.div(flat_index, candidate_count, rounding_mode="floor").item()
            )
            candidate_index = int((flat_index % candidate_count).item())
            if used_tracks[track_index] or used_candidates[candidate_index]:
                continue
            assignment[track_index] = candidate_index
            used_tracks[track_index] = True
            used_candidates[candidate_index] = True
            if bool(used_tracks.all()):
                break
        if bool((assignment < 0).any()):
            remaining_tracks = torch.nonzero(assignment < 0, as_tuple=False).flatten()
            remaining_candidates = torch.nonzero(
                ~used_candidates,
                as_tuple=False,
            ).flatten()
            assignment[remaining_tracks] = remaining_candidates
        return assignment
