from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class CLIPBackbone(nn.Module):
    """Frozen HuggingFace CLIP image encoder with multi-scale patch features."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch16",
        device: Optional[str] = None,
        pyramid_layers: Optional[Dict[str, int]] = None,
    ):
        super().__init__()
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self.pyramid_layers = pyramid_layers or {"low": 3, "mid": 6, "high": -1}
        try:
            self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
            self.model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        except OSError:
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.projection_dim = int(self.model.config.projection_dim)

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is None or device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image], batch_size: int = 16) -> torch.Tensor:
        """Backward-compatible API: return normalized global image embeddings."""
        outputs = self.encode_images_with_patches(images, batch_size=batch_size)
        return outputs["global_features"]

    @torch.no_grad()
    def encode_images_with_patches(self, images: List[Image.Image], batch_size: int = 16) -> Dict[str, object]:
        """Return global features plus low/mid/high CLIP patch features."""
        global_embeddings = []
        pyramid_embeddings = {name: [] for name in self.pyramid_layers}
        patch_grid_size = None

        for start in range(0, len(images), batch_size):
            batch_images = images[start : start + batch_size]
            inputs = self.processor(images=batch_images, return_tensors="pt", padding=True).to(self.device)
            vision_outputs = self.model.vision_model(pixel_values=inputs["pixel_values"], output_hidden_states=True)
            pooled_output = vision_outputs.pooler_output
            global_features = self.model.visual_projection(pooled_output)
            global_features = F.normalize(global_features, dim=-1)

            hidden_states = vision_outputs.hidden_states
            reference_features = None
            for scale_name, layer_index in self.pyramid_layers.items():
                resolved_index = layer_index if layer_index >= 0 else len(hidden_states) + layer_index
                resolved_index = max(0, min(resolved_index, len(hidden_states) - 1))
                patch_tokens = hidden_states[resolved_index][:, 1:, :]
                patch_features = self.model.visual_projection(patch_tokens)
                patch_features = F.normalize(patch_features, dim=-1)
                pyramid_embeddings[scale_name].append(patch_features.cpu())
                if scale_name == "high":
                    reference_features = patch_features

            if reference_features is None:
                reference_features = self.model.visual_projection(vision_outputs.last_hidden_state[:, 1:, :])
            num_patches = reference_features.shape[1]
            grid_side = int(num_patches ** 0.5)
            patch_grid_size = (grid_side, grid_side)
            global_embeddings.append(global_features.cpu())

        pyramid_features = {name: torch.cat(items, dim=0) for name, items in pyramid_embeddings.items()}
        return {
            "global_features": torch.cat(global_embeddings, dim=0),
            "patch_features": pyramid_features.get("high", next(iter(pyramid_features.values()))),
            "pyramid_patch_features": pyramid_features,
            "patch_grid_size": patch_grid_size,
        }
