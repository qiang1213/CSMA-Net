from typing import Dict, List

import torch
import torch.nn as nn


BEHAVIOR_TYPES: List[str] = [
    "normal_motion",
    "stopped",
    "wrong_direction",
    "pedestrian_motion",
    "lateral_intrusion",
    "unstable_motion",
]


class MotionBehaviorEncoder(nn.Module):
    """Convert lightweight Patch trajectories into frame-level behavior features."""

    def __init__(self, output_dim: int = 128, behavior_types: List[str] = None):
        super().__init__()
        self.behavior_types = behavior_types or BEHAVIOR_TYPES
        self.legacy_feature_dim = 8
        self.dynamic_feature_dim = 8
        self.feature_dim = self.legacy_feature_dim + self.dynamic_feature_dim
        self.mlp = nn.Sequential(
            nn.Linear(self.legacy_feature_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(output_dim, len(self.behavior_types))

    def forward(
        self,
        track_positions: torch.Tensor,
        track_features: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode a trajectory sequence as one event-level representation."""
        frame_attributes = self.frame_attributes(track_positions)
        return self.encode_attributes(frame_attributes.mean(dim=0, keepdim=True))

    def encode_attributes(self, behavior_attributes: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode cached trajectory statistics with the legacy behavior head."""
        legacy_attributes = behavior_attributes[..., : self.legacy_feature_dim]
        track_embeddings = self.mlp(legacy_attributes)
        behavior_logits = self.classifier(track_embeddings)
        return {
            "behavior_embedding": track_embeddings.mean(dim=0, keepdim=True),
            "behavior_logits": behavior_logits.mean(dim=0, keepdim=True),
            "behavior_attributes": behavior_attributes,
            "dynamic_attributes": behavior_attributes[..., self.legacy_feature_dim :],
        }

    def frame_attributes(self, track_positions: torch.Tensor) -> torch.Tensor:
        """Convert K Patch trajectories into one 16-D descriptor per frame."""
        _, time_steps, _ = track_positions.shape
        if time_steps <= 1:
            return torch.zeros(
                max(time_steps, 1),
                self.feature_dim,
                dtype=track_positions.dtype,
                device=track_positions.device,
            )

        displacement = torch.zeros_like(track_positions)
        displacement[:, 1:] = track_positions[:, 1:] - track_positions[:, :-1]
        velocity = torch.norm(displacement, dim=-1)
        acceleration = torch.zeros_like(velocity)
        acceleration[:, 1:] = velocity[:, 1:] - velocity[:, :-1]
        cumulative = track_positions - track_positions[:, :1]

        mean_velocity = velocity.mean(dim=0)
        max_velocity = velocity.max(dim=0).values
        mean_acceleration = acceleration.abs().mean(dim=0)
        total_displacement = torch.norm(cumulative, dim=-1).mean(dim=0)
        lateral_displacement = cumulative[..., 0].abs().mean(dim=0)
        stay_ratio = (velocity < 0.02).float().mean(dim=0)
        direction_sign = torch.sign(displacement[..., 1]).mean(dim=0)
        trajectory_consistency = 1.0 / (1.0 + acceleration.abs().mean(dim=0))
        legacy_attributes = torch.stack(
            [
                mean_velocity,
                max_velocity,
                mean_acceleration,
                total_displacement,
                lateral_displacement,
                stay_ratio,
                direction_sign,
                trajectory_consistency,
            ],
            dim=-1,
        )
        dynamic_attributes = self._dynamic_frame_attributes(
            track_positions,
            displacement,
            velocity,
            acceleration,
            stay_ratio,
        )
        return torch.cat([legacy_attributes, dynamic_attributes], dim=-1)

    @staticmethod
    def _dynamic_frame_attributes(
        track_positions: torch.Tensor,
        displacement: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
        stay_ratio: torch.Tensor,
    ) -> torch.Tensor:
        """Describe sustained turning, impact-like changes, and track interactions."""
        _, time_steps, _ = track_positions.shape
        eps = 1e-4
        heading = torch.atan2(displacement[..., 1], displacement[..., 0])
        heading_delta = torch.zeros_like(heading)
        if time_steps > 2:
            raw_delta = heading[:, 2:] - heading[:, 1:-1]
            wrapped_delta = torch.atan2(torch.sin(raw_delta), torch.cos(raw_delta))
            valid = (velocity[:, 2:] > eps) & (velocity[:, 1:-1] > eps)
            heading_delta[:, 2:] = torch.where(
                valid,
                wrapped_delta,
                torch.zeros_like(wrapped_delta),
            )

        abs_turn = heading_delta.abs()
        turn_rate = abs_turn.mean(dim=0) / torch.pi
        signed_turn = heading_delta.mean(dim=0) / torch.pi
        turn_consistency = (
            heading_delta.mean(dim=0).abs()
            / abs_turn.mean(dim=0).clamp_min(eps)
        ).clamp(0.0, 1.0)

        jerk = torch.zeros_like(acceleration)
        if time_steps > 2:
            jerk[:, 2:] = acceleration[:, 2:] - acceleration[:, 1:-1]
        mean_jerk = jerk.abs().mean(dim=0)

        mean_speed = velocity.mean(dim=0)
        speed_drop = torch.zeros_like(mean_speed)
        if time_steps > 1:
            speed_drop[1:] = (
                (mean_speed[:-1] - mean_speed[1:]).clamp_min(0.0)
                / mean_speed[:-1].clamp_min(0.01)
            ).clamp_max(3.0)
        impact_then_still = acceleration.abs().mean(dim=0) * stay_ratio

        pair_closing = torch.zeros(
            time_steps,
            dtype=track_positions.dtype,
            device=track_positions.device,
        )
        proximity = torch.zeros_like(pair_closing)
        num_tracks = track_positions.shape[0]
        if num_tracks > 1:
            pair_indices = torch.triu_indices(
                num_tracks,
                num_tracks,
                offset=1,
                device=track_positions.device,
            )
            first = track_positions[pair_indices[0]]
            second = track_positions[pair_indices[1]]
            distances = torch.norm(first - second, dim=-1)
            min_distance = distances.min(dim=0).values
            proximity = ((0.25 - min_distance).clamp_min(0.0) / 0.25).clamp_max(1.0)
            if time_steps > 1:
                closing = (distances[:, :-1] - distances[:, 1:]).clamp_min(0.0)
                pair_closing[1:] = closing.max(dim=0).values

        return torch.stack(
            [
                turn_rate,
                signed_turn,
                turn_consistency,
                mean_jerk,
                speed_drop,
                impact_then_still,
                pair_closing,
                proximity,
            ],
            dim=-1,
        )

    def encode_frame_attributes(self, frame_attributes: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Encode one cached trajectory descriptor for every video frame."""
        legacy_attributes = frame_attributes[..., : self.legacy_feature_dim]
        dynamic_attributes = frame_attributes[..., self.legacy_feature_dim :]
        frame_embeddings = self.mlp(legacy_attributes)
        frame_logits = self.classifier(frame_embeddings)
        return {
            "frame_behavior_embeddings": frame_embeddings,
            "behavior_embedding": frame_embeddings.mean(dim=0, keepdim=True),
            "frame_behavior_logits": frame_logits,
            "behavior_logits": frame_logits.mean(dim=0, keepdim=True),
            "behavior_attributes": frame_attributes,
            "dynamic_attributes": dynamic_attributes,
        }
