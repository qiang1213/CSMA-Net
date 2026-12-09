from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class VisualLocalAttention(nn.Module):
    """Learn where to inspect from global and patch visual features."""

    def __init__(
        self,
        feature_dim: int,
        attention_dim: int = 128,
        top_k: int = 5,
        mode: str = "learned_global",
        learned_weight: float = 1.0,
        context_residual_weight: float = 0.5,
        temperature: float = 1.0,
        **_legacy_kwargs,
    ):
        super().__init__()
        self.top_k = int(top_k)
        self.mode = str(mode or "learned_global").strip().lower()
        self.learned_weight = max(0.0, float(learned_weight))
        self.context_residual_weight = max(0.0, float(context_residual_weight))
        self.temperature = max(float(temperature), 1e-4)
        hidden_dim = max(8, int(attention_dim))
        self.global_projection = nn.Linear(int(feature_dim), hidden_dim, bias=False)
        self.patch_projection = nn.Linear(int(feature_dim), hidden_dim, bias=False)
        self.response_projection = nn.Linear(hidden_dim, 1, bias=True)
        nn.init.xavier_uniform_(self.global_projection.weight)
        nn.init.xavier_uniform_(self.patch_projection.weight)
        nn.init.xavier_uniform_(self.response_projection.weight)
        self.response_projection.weight.data.mul_(0.01)
        nn.init.zeros_(self.response_projection.bias)

    def forward(
        self,
        patch_features: torch.Tensor,
        global_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Generate attention; text is used only after Top-K patch selection."""
        patch_features = F.normalize(patch_features.float(), dim=-1)
        global_features = F.normalize(global_features.float(), dim=-1)
        global_similarity = torch.einsum("td,tnd->tn", global_features, patch_features)
        context_residual = 1.0 - global_similarity
        patch_keys = self.patch_projection(patch_features)
        if self.mode in {"patch", "patch_only", "local_only"}:
            # Content-only baseline for isolating the contribution of global guidance.
            learned_response = self.response_projection(torch.tanh(patch_keys)).squeeze(-1)
        else:
            global_query = self.global_projection(global_features).unsqueeze(1)
            learned_response = self.response_projection(
                torch.tanh(global_query + patch_keys)
            ).squeeze(-1)
        if self.mode in {"global", "global_similarity", "legacy"}:
            attention_scores = global_similarity
        elif self.mode in {"patch", "patch_only", "local_only"}:
            attention_scores = self.learned_weight * learned_response
        else:
            attention_scores = (
                self.learned_weight * learned_response
                + self.context_residual_weight * context_residual
            )
        attention_weights = torch.softmax(attention_scores / self.temperature, dim=-1)
        enhanced_patch_features = patch_features * attention_weights.unsqueeze(-1)
        top_k = min(max(self.top_k, 1), patch_features.shape[1])
        topk_weights, topk_indices = torch.topk(attention_weights, k=top_k, dim=-1)
        topk_scores = torch.gather(attention_scores, dim=-1, index=topk_indices)
        return {
            "enhanced_patch_features": enhanced_patch_features,
            "patch_attention_scores": attention_scores,
            "attention_weights": attention_weights,
            "learned_response_scores": learned_response,
            "global_similarity_scores": global_similarity,
            "context_residual_scores": context_residual,
            "topk_scores": topk_scores,
            "topk_weights": topk_weights,
            "topk_indices": topk_indices,
        }

    @staticmethod
    def motion_proposals(patch_features, global_features, top_k, grid_size):
        """Weight-independent context proposals for cacheable motion preprocessing."""
        patches = F.normalize(patch_features.detach().float(), dim=-1)
        context = F.normalize(global_features.detach().float(), dim=-1)
        residual = 1.0 - torch.einsum("td,tnd->tn", context, patches)
        k = min(max(int(top_k), 1), patches.shape[1])
        indices = residual.argsort(dim=-1, descending=True, stable=True)[:, :k]
        positions = VisualLocalAttention.indices_to_positions(indices, grid_size)
        return indices, positions

    @staticmethod
    def indices_to_positions(topk_indices: torch.Tensor, grid_size: Tuple[int, int]) -> torch.Tensor:
        """Convert patch indices to normalized grid coordinates in [x, y] order."""
        grid_h, grid_w = grid_size
        y = torch.div(topk_indices, grid_w, rounding_mode="floor").float()
        x = (topk_indices % grid_w).float()
        return torch.stack([x / max(grid_w - 1, 1), y / max(grid_h - 1, 1)], dim=-1)
