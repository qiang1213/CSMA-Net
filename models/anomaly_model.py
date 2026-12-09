from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from data.frame_dataset import FrameDataset
from models.clip_backbone import CLIPBackbone
from models.global_screening import GlobalScreening
from models.motion_behavior_encoder import MotionBehaviorEncoder
from models.optical_flow_encoder import OpticalFlowEncoder
from models.patch_tracker import PatchTracker
from models.temporal_transformer import TemporalTransformer
from models.text_prompt_encoder import DEFAULT_PROMPTS, TextPromptEncoder
from models.visual_local_attention import VisualLocalAttention
from utils.feature_cache import FeatureCache


class ResidualFeatureAdapter(nn.Module):
    """Small trainable adapter for frozen CLIP-domain features."""

    def __init__(self, dim: int, bottleneck: int = 128, scale: float = 0.2):
        super().__init__()
        bottleneck = max(8, int(bottleneck))
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.up(F.gelu(self.down(self.norm(features))))
        return F.normalize(features + self.scale * residual, dim=-1)


class LowRankFeatureAdapter(nn.Module):
    """LoRA-style low-rank residual adapter for frozen CLIP embeddings."""

    def __init__(self, dim: int, rank: int = 8, scale: float = 0.1, dropout: float = 0.0):
        super().__init__()
        rank = max(1, int(rank))
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        self.dropout = nn.Dropout(max(0.0, min(float(dropout), 1.0)))
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.up(self.dropout(self.down(self.norm(features.float()))))
        return F.normalize(features.float() + self.scale * residual, dim=-1)


class HighwayAnomalyModel(nn.Module):
    """Weakly supervised highway anomaly detector with frozen CLIP features."""

    def __init__(
        self,
        clip_model: str = "openai/clip-vit-base-patch16",
        threshold: float = 0.05,
        decision_threshold: float = 0.5,
        frame_threshold: float = 0.5,
        use_contextual_localization: bool = False,
        contextual_localization_scale: float = 1.0,
        localization_frame_threshold: Optional[float] = None,
        batch_size: int = 16,
        device: Optional[str] = "auto",
        prompts: Optional[Dict] = None,
        top_k: int = 5,
        local_attention_mode: str = "learned_global",
        local_attention_local_text_weight: float = 1.0,
        local_attention_context_residual_weight: float = 0.5,
        local_attention_temperature: float = 1.0,
        local_attention_class_prior_temperature: float = 0.1,
        local_attention_dim: int = 128,
        local_attention_learned_weight: float = 1.0,
        local_match_max_weight: float = 0.6,
        local_match_topk_path_weight: float = 1.0,
        patch_tracker_one_to_one: bool = False,
        patch_tracker_flow_prior_weight: float = 0.5,
        pyramid_layers: Optional[Dict[str, int]] = None,
        multiscale_fusion_mode: str = "low_mid_mean",
        multiscale_residual_max_weight: float = 0.35,
        multiscale_residual_init_weight: float = 0.05,
        multiscale_gate_hidden_dim: int = 64,
        flow_backend: str = "farneback",
        flow_use_local_regions: bool = True,
        flow_local_radius_ratio: float = 1.0 / 18.0,
        flow_compensate_global_motion: bool = True,
        flow_use_motion_regions: bool = True,
        flow_motion_region_top_k: int = 5,
        flow_motion_saliency_percentile: float = 90.0,
        flow_motion_saliency_min_score: float = 0.45,
        flow_motion_region_mode: str = "prefer_motion",
        flow_use_tracking_prior: bool = False,
        motion_feature_scale: float = 0.5,
        behavior_feature_scale: float = 0.7,
        min_segment_length: int = 1,
        frame_smoothing_window: int = 5,
        segment_merge_gap: int = 2,
        segment_proposal_mode: str = "single",
        segment_proposal_relative_thresholds: Optional[List[float]] = None,
        segment_proposal_max_per_video: int = 4,
        segment_proposal_nms_iou: float = 0.75,
        segment_score_source: str = "postprocessed",
        segment_frame_threshold: Optional[float] = None,
        temporal_attention_window: int = 9,
        class_threshold: float = 0.5,
        max_predicted_classes: int = 3,
        class_gate_weight: float = 0.25,
        text_alignment_temperature: float = 0.1,
        class_text_fusion_weight: float = 0.35,
        clip_class_fusion_weight: float = 0.25,
        local_class_fusion_weight: float = 0.25,
        behavior_class_fusion_weight: float = 0.15,
        dynamic_class_fusion_weight: float = 0.20,
        event_class_fusion_weight: float = 0.35,
        event_class_temperature: float = 0.2,
        segment_class_learned_weight: float = 0.40,
        segment_class_text_weight: float = 0.20,
        segment_class_clip_weight: float = 0.18,
        segment_class_local_weight: float = 0.18,
        segment_class_event_weight: float = 0.16,
        segment_class_behavior_weight: float = 0.08,
        segment_class_dynamic_weight: float = 0.20,
        segment_class_visual_prototype_weight: float = 0.25,
        segment_class_topk_ratio: float = 0.30,
        segment_classwise_topk_ratio: float = 0.10,
        segment_pool_anomaly_topk_weight: float = 0.45,
        segment_pool_class_topk_weight: float = 0.35,
        segment_pool_anomaly_attention_weight: float = 0.20,
        segment_evidence_calibrator_scale: float = 0.25,
        use_classwise_evidence_gate: bool = False,
        use_cross_class_evidence_calibrator: bool = False,
        cross_class_evidence_calibrator_scale: float = 0.25,
        frame_score_fusion_alpha: float = 0.25,
        frame_score_source: str = "learned",
        frame_residual_scale: float = 1.0,
        frame_clip_prior_weight: float = 0.0,
        frame_peak_sharpening_weight: float = 0.0,
        frame_peak_sharpening_quantile: float = 0.65,
        frame_peak_sharpening_temperature: float = 10.0,
        frame_peak_min_scale: float = 0.45,
        class_logit_adjustment_strength: float = 0.0,
        use_domain_adapter: bool = True,
        domain_adapter_bottleneck: int = 128,
        domain_adapter_scale: float = 0.2,
        use_clip_lora_adapter: bool = False,
        clip_lora_rank: int = 8,
        clip_lora_scale: float = 0.1,
        clip_lora_dropout: float = 0.05,
        use_text_lora_adapter: bool = False,
        text_lora_rank: int = 8,
        text_lora_scale: float = 0.1,
        frame_clip_prior_source: str = "clip",
        use_text_prototype_adapter: bool = True,
        text_prototype_scale: float = 0.1,
        train_domain_adapter: bool = True,
        train_visual_lora_adapter: bool = True,
        train_text_lora_adapter: bool = True,
        train_text_prototype_adapter: bool = True,
        feature_cache_dir: Optional[str] = None,
        ablations: Optional[Dict[str, bool]] = None,
    ):
        super().__init__()
        self.clip_model = clip_model
        self.threshold = threshold
        self.decision_threshold = decision_threshold
        self.frame_threshold = frame_threshold
        self.use_contextual_localization = bool(use_contextual_localization)
        self.contextual_localization_scale = max(
            0.0, float(contextual_localization_scale)
        )
        self.localization_frame_threshold = (
            float(frame_threshold)
            if localization_frame_threshold is None
            else float(localization_frame_threshold)
        )
        self.batch_size = batch_size
        self.device_value = device
        self.prompts = prompts or DEFAULT_PROMPTS
        self.top_k = top_k
        self.local_attention_mode = str(local_attention_mode or "learned_global").strip().lower()
        self.local_attention_local_text_weight = max(0.0, float(local_attention_local_text_weight))
        self.local_attention_context_residual_weight = max(
            0.0,
            float(local_attention_context_residual_weight),
        )
        self.local_attention_temperature = max(float(local_attention_temperature), 1e-4)
        self.local_attention_class_prior_temperature = max(
            float(local_attention_class_prior_temperature),
            1e-4,
        )
        self.local_attention_dim = max(8, int(local_attention_dim))
        self.local_attention_learned_weight = max(0.0, float(local_attention_learned_weight))
        self.local_match_max_weight = min(max(float(local_match_max_weight), 0.0), 1.0)
        self.local_match_topk_path_weight = min(
            max(float(local_match_topk_path_weight), 0.0),
            1.0,
        )
        self.patch_tracker_one_to_one = bool(patch_tracker_one_to_one)
        self.patch_tracker_flow_prior_weight = max(
            0.0,
            min(float(patch_tracker_flow_prior_weight), 1.0),
        )
        self.multiscale_fusion_mode = str(
            multiscale_fusion_mode or "low_mid_mean"
        ).strip().lower()
        if self.multiscale_fusion_mode not in {"low_mid_mean", "adaptive_high"}:
            raise ValueError(
                "multiscale_fusion_mode must be 'low_mid_mean' or 'adaptive_high'"
            )
        self.multiscale_residual_max_weight = max(
            0.0, float(multiscale_residual_max_weight)
        )
        self.multiscale_residual_init_weight = max(
            0.0,
            min(
                float(multiscale_residual_init_weight),
                self.multiscale_residual_max_weight,
            ),
        )
        self.multiscale_gate_hidden_dim = max(8, int(multiscale_gate_hidden_dim))
        self.flow_backend = flow_backend
        self.flow_use_local_regions = bool(flow_use_local_regions)
        self.flow_local_radius_ratio = max(float(flow_local_radius_ratio), 1e-4)
        self.flow_compensate_global_motion = bool(flow_compensate_global_motion)
        self.flow_use_motion_regions = bool(flow_use_motion_regions)
        self.flow_motion_region_top_k = max(0, int(flow_motion_region_top_k))
        self.flow_motion_saliency_percentile = max(
            50.0,
            min(float(flow_motion_saliency_percentile), 99.9),
        )
        self.flow_motion_saliency_min_score = max(
            0.0,
            min(float(flow_motion_saliency_min_score), 1.0),
        )
        self.flow_motion_region_mode = str(flow_motion_region_mode or "prefer_motion").strip().lower()
        self.flow_use_tracking_prior = bool(flow_use_tracking_prior)
        self.motion_feature_scale = max(0.0, float(motion_feature_scale))
        self.behavior_feature_scale = max(0.0, float(behavior_feature_scale))
        self.min_segment_length = min_segment_length
        self.frame_smoothing_window = max(1, int(frame_smoothing_window))
        if self.frame_smoothing_window % 2 == 0:
            self.frame_smoothing_window += 1
        self.localization_smoothing_window = self.frame_smoothing_window
        self.segment_merge_gap = max(0, int(segment_merge_gap))
        self.segment_proposal_mode = str(segment_proposal_mode or "single").strip().lower()
        self.segment_proposal_relative_thresholds = [
            max(0.0, min(float(value), 1.0))
            for value in (segment_proposal_relative_thresholds or [])
        ]
        self.segment_proposal_max_per_video = max(1, int(segment_proposal_max_per_video))
        self.segment_proposal_nms_iou = max(0.0, min(float(segment_proposal_nms_iou), 1.0))
        self.segment_score_source = str(segment_score_source or "postprocessed").strip().lower()
        self.segment_frame_threshold = (
            None if segment_frame_threshold is None else float(segment_frame_threshold)
        )
        self.temporal_attention_window = max(1, int(temporal_attention_window))
        self.class_threshold = float(class_threshold)
        self.max_predicted_classes = max(1, int(max_predicted_classes))
        self.class_gate_weight = max(0.0, min(float(class_gate_weight), 1.0))
        self.text_alignment_temperature = max(float(text_alignment_temperature), 1e-4)
        self.class_text_fusion_weight = max(0.0, float(class_text_fusion_weight))
        self.clip_class_fusion_weight = max(0.0, float(clip_class_fusion_weight))
        self.local_class_fusion_weight = max(0.0, float(local_class_fusion_weight))
        self.behavior_class_fusion_weight = max(0.0, float(behavior_class_fusion_weight))
        self.dynamic_class_fusion_weight = max(0.0, float(dynamic_class_fusion_weight))
        self.event_class_fusion_weight = max(0.0, float(event_class_fusion_weight))
        self.event_class_temperature = max(float(event_class_temperature), 1e-4)
        self.segment_class_learned_weight = max(0.0, float(segment_class_learned_weight))
        self.segment_class_text_weight = max(0.0, float(segment_class_text_weight))
        self.segment_class_clip_weight = max(0.0, float(segment_class_clip_weight))
        self.segment_class_local_weight = max(0.0, float(segment_class_local_weight))
        self.segment_class_event_weight = max(0.0, float(segment_class_event_weight))
        self.segment_class_behavior_weight = max(0.0, float(segment_class_behavior_weight))
        self.segment_class_dynamic_weight = max(0.0, float(segment_class_dynamic_weight))
        self.segment_class_visual_prototype_weight = max(
            0.0,
            float(segment_class_visual_prototype_weight),
        )
        self.segment_class_topk_ratio = max(0.01, min(float(segment_class_topk_ratio), 1.0))
        self.segment_classwise_topk_ratio = max(
            0.01,
            min(float(segment_classwise_topk_ratio), 1.0),
        )
        pooling_weights = torch.tensor(
            [
                max(0.0, float(segment_pool_anomaly_topk_weight)),
                max(0.0, float(segment_pool_class_topk_weight)),
                max(0.0, float(segment_pool_anomaly_attention_weight)),
            ],
            dtype=torch.float32,
        )
        if float(pooling_weights.sum().item()) <= 0:
            pooling_weights = torch.tensor([0.45, 0.35, 0.20], dtype=torch.float32)
        pooling_weights = pooling_weights / pooling_weights.sum()
        self.segment_pool_anomaly_topk_weight = float(pooling_weights[0].item())
        self.segment_pool_class_topk_weight = float(pooling_weights[1].item())
        self.segment_pool_anomaly_attention_weight = float(pooling_weights[2].item())
        self.segment_evidence_calibrator_scale = max(
            0.0,
            float(segment_evidence_calibrator_scale),
        )
        self.use_classwise_evidence_gate = bool(use_classwise_evidence_gate)
        self.use_cross_class_evidence_calibrator = bool(
            use_cross_class_evidence_calibrator
        )
        self.cross_class_evidence_calibrator_scale = max(
            0.0,
            float(cross_class_evidence_calibrator_scale),
        )
        self.frame_score_fusion_alpha = max(0.0, min(float(frame_score_fusion_alpha), 1.0))
        self.frame_score_source = str(frame_score_source or "learned").strip().lower()
        self.frame_residual_scale = max(0.0, float(frame_residual_scale))
        self.frame_clip_prior_weight = max(0.0, min(float(frame_clip_prior_weight), 1.0))
        self.frame_peak_sharpening_weight = max(
            0.0,
            min(float(frame_peak_sharpening_weight), 1.0),
        )
        self.frame_peak_sharpening_quantile = max(
            0.05,
            min(float(frame_peak_sharpening_quantile), 0.95),
        )
        self.frame_peak_sharpening_temperature = max(
            float(frame_peak_sharpening_temperature),
            1e-3,
        )
        self.frame_peak_min_scale = max(0.0, min(float(frame_peak_min_scale), 1.0))
        self.class_logit_adjustment_strength = max(0.0, float(class_logit_adjustment_strength))
        self.use_domain_adapter = bool(use_domain_adapter)
        self.domain_adapter_bottleneck = int(domain_adapter_bottleneck)
        self.domain_adapter_scale = float(domain_adapter_scale)
        self.use_clip_lora_adapter = bool(use_clip_lora_adapter)
        self.clip_lora_rank = int(clip_lora_rank)
        self.clip_lora_scale = float(clip_lora_scale)
        self.clip_lora_dropout = float(clip_lora_dropout)
        self.use_text_lora_adapter = bool(use_text_lora_adapter)
        self.text_lora_rank = int(text_lora_rank)
        self.text_lora_scale = float(text_lora_scale)
        self.frame_clip_prior_source = str(frame_clip_prior_source or "clip").strip().lower()
        self.use_text_prototype_adapter = bool(use_text_prototype_adapter)
        self.text_prototype_scale = max(0.0, float(text_prototype_scale))
        self.train_domain_adapter = bool(train_domain_adapter)
        self.train_visual_lora_adapter = bool(train_visual_lora_adapter)
        self.train_text_lora_adapter = bool(train_text_lora_adapter)
        self.train_text_prototype_adapter = bool(train_text_prototype_adapter)
        self.feature_cache = FeatureCache(feature_cache_dir)
        training_cache_dir = str(Path(feature_cache_dir) / "training_inputs") if feature_cache_dir else None
        self.training_input_cache = FeatureCache(training_cache_dir)
        self._text_outputs_cache = None
        self.ablations = {
            "use_multiscale": True,
            "use_local_text": True,
            "use_motion": True,
            "use_optical_flow": True,
            "use_behavior": True,
            "use_temporal": True,
        }
        if ablations:
            self.ablations.update(ablations)
        # ``use_motion`` remains the backwards-compatible master switch.
        if not bool(self.ablations["use_motion"]):
            self.ablations["use_optical_flow"] = False
            self.ablations["use_behavior"] = False

        self.image_encoder = CLIPBackbone(model_name=clip_model, device=device, pyramid_layers=pyramid_layers)
        self.text_encoder = TextPromptEncoder(model_name=clip_model, device=device, prompts=self.prompts)
        self.class_names = self.text_encoder.class_names
        self.scale_fusion_gate = nn.Sequential(
            nn.LayerNorm(self.image_encoder.projection_dim),
            nn.Linear(
                self.image_encoder.projection_dim,
                self.multiscale_gate_hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(self.multiscale_gate_hidden_dim, 2),
        )
        nn.init.zeros_(self.scale_fusion_gate[-1].weight)
        if self.multiscale_residual_max_weight > 0:
            initial_ratio = (
                self.multiscale_residual_init_weight
                / self.multiscale_residual_max_weight
            )
            initial_ratio = min(max(initial_ratio, 1e-4), 1.0 - 1e-4)
            initial_bias = torch.logit(torch.tensor(initial_ratio)).item()
        else:
            initial_bias = -10.0
        nn.init.constant_(self.scale_fusion_gate[-1].bias, initial_bias)
        self.screening = GlobalScreening(
            class_names=self.class_names,
            threshold=threshold,
            min_segment_length=min_segment_length,
            merge_gap=self.segment_merge_gap,
        )
        self.local_attention = VisualLocalAttention(
            feature_dim=self.image_encoder.projection_dim,
            attention_dim=self.local_attention_dim,
            top_k=top_k,
            mode=self.local_attention_mode,
            learned_weight=self.local_attention_learned_weight,
            context_residual_weight=self.local_attention_context_residual_weight,
            temperature=self.local_attention_temperature,
        )
        self.patch_tracker = PatchTracker(
            one_to_one=self.patch_tracker_one_to_one,
            flow_prior_weight=self.patch_tracker_flow_prior_weight,
        )
        self.flow_encoder = OpticalFlowEncoder(
            output_dim=128,
            backend=flow_backend,
            use_local_regions=self.flow_use_local_regions,
            local_radius_ratio=self.flow_local_radius_ratio,
            compensate_global_motion=self.flow_compensate_global_motion,
            use_motion_regions=self.flow_use_motion_regions,
            motion_region_top_k=self.flow_motion_region_top_k,
            motion_saliency_percentile=self.flow_motion_saliency_percentile,
            motion_saliency_min_score=self.flow_motion_saliency_min_score,
            motion_region_mode=self.flow_motion_region_mode,
        )
        self.behavior_encoder = MotionBehaviorEncoder(output_dim=128)
        self.motion_event_classifier = nn.Sequential(
            nn.Linear(self.behavior_encoder.dynamic_feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, len(self.class_names) - 1),
        )
        nn.init.zeros_(self.motion_event_classifier[-1].weight)
        nn.init.zeros_(self.motion_event_classifier[-1].bias)
        self.domain_adapter = ResidualFeatureAdapter(
            self.image_encoder.projection_dim,
            bottleneck=self.domain_adapter_bottleneck,
            scale=self.domain_adapter_scale,
        )
        self.visual_clip_lora_adapter = LowRankFeatureAdapter(
            self.image_encoder.projection_dim,
            rank=self.clip_lora_rank,
            scale=self.clip_lora_scale,
            dropout=self.clip_lora_dropout,
        )
        self.text_clip_lora_adapter = LowRankFeatureAdapter(
            self.image_encoder.projection_dim,
            rank=self.text_lora_rank,
            scale=self.text_lora_scale,
            dropout=0.0,
        )
        self.text_prototype_delta = nn.Parameter(
            torch.zeros(len(self.class_names) - 1, self.image_encoder.projection_dim)
        )
        self.register_buffer(
            "class_logit_prior_bias",
            torch.zeros(len(self.class_names) - 1, dtype=torch.float32),
        )
        self.register_buffer(
            "visual_class_prototypes",
            torch.zeros(
                len(self.class_names) - 1,
                self.image_encoder.projection_dim,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "visual_class_prototype_valid",
            torch.zeros(len(self.class_names) - 1, dtype=torch.bool),
        )
        self.register_buffer(
            "visual_class_prototype_bank",
            torch.zeros(
                len(self.class_names) - 1,
                3,
                self.image_encoder.projection_dim,
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            "visual_class_prototype_bank_valid",
            torch.zeros(len(self.class_names) - 1, 3, dtype=torch.bool),
        )

        feature_dim = self.image_encoder.projection_dim + 1 + 128 + 128
        self.temporal_transformer = TemporalTransformer(
            input_dim=feature_dim,
            attention_window=self.temporal_attention_window,
        )
        self.classifier = nn.Linear(512, len(self.class_names) - 1)
        self.anomaly_classifier = nn.Linear(512, 1)
        self.frame_score_fusion = nn.Linear(5, 1)
        self.frame_residual_calibrator = nn.Sequential(
            nn.LayerNorm(5),
            nn.Linear(5, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.contextual_localization_head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )
        self.text_projection = nn.Linear(512, self.image_encoder.projection_dim)
        self.event_class_norm = nn.LayerNorm(512)
        self.event_class_queries = nn.Parameter(torch.empty(len(self.class_names) - 1, 512))
        self.event_class_bias = nn.Parameter(torch.zeros(len(self.class_names) - 1))
        self.frame_classifier = nn.Linear(feature_dim, len(self.class_names) - 1)
        self.frame_anomaly_classifier = nn.Linear(feature_dim, 1)
        self.frame_text_projection = nn.Linear(feature_dim, self.image_encoder.projection_dim)
        self.segment_evidence_weights = nn.Parameter(
            torch.zeros(len(self.class_names) - 1, 7)
        )
        self.segment_evidence_bias = nn.Parameter(
            torch.zeros(len(self.class_names) - 1)
        )
        initial_evidence_weights = torch.tensor(
            [
                self.segment_class_learned_weight,
                self.segment_class_text_weight,
                self.segment_class_clip_weight,
                self.segment_class_local_weight,
                self.segment_class_visual_prototype_weight,
                self.segment_class_event_weight,
                self.segment_class_behavior_weight,
            ],
            dtype=torch.float32,
        ).clamp_min(1e-6)
        self.segment_evidence_gate_logits = nn.Parameter(
            initial_evidence_weights.log().unsqueeze(0).repeat(len(self.class_names) - 1, 1)
        )
        evidence_dim = (len(self.class_names) - 1) * 7
        self.cross_class_evidence_calibrator = nn.Sequential(
            nn.LayerNorm(evidence_dim),
            nn.Linear(evidence_dim, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, len(self.class_names) - 1),
        )
        nn.init.zeros_(self.cross_class_evidence_calibrator[-1].weight)
        nn.init.zeros_(self.cross_class_evidence_calibrator[-1].bias)
        nn.init.xavier_uniform_(self.event_class_queries)
        self._init_frame_score_fusion()
        nn.init.zeros_(self.frame_residual_calibrator[-1].weight)
        nn.init.zeros_(self.frame_residual_calibrator[-1].bias)
        nn.init.zeros_(self.contextual_localization_head[-1].weight)
        nn.init.zeros_(self.contextual_localization_head[-1].bias)
        self.to(self.runtime_device)

    @property
    def runtime_device(self) -> torch.device:
        return self.image_encoder.device

    def trainable_parameters(self):
        conditional_modules = [
            (self.domain_adapter, self.use_domain_adapter and self.train_domain_adapter),
            (self.visual_clip_lora_adapter, self.use_clip_lora_adapter and self.train_visual_lora_adapter),
            (self.text_clip_lora_adapter, self.use_text_lora_adapter and self.train_text_lora_adapter),
        ]
        for module, enabled in conditional_modules:
            for parameter in module.parameters():
                parameter.requires_grad = bool(enabled)
                if enabled:
                    yield parameter

        always_train_modules = [
            self.scale_fusion_gate,
            self.local_attention,
            self.flow_encoder.projection,
            self.behavior_encoder,
            self.motion_event_classifier,
            self.temporal_transformer,
            self.classifier,
            self.anomaly_classifier,
            self.frame_score_fusion,
            self.frame_residual_calibrator,
            self.contextual_localization_head,
            self.text_projection,
            self.event_class_norm,
            self.frame_classifier,
            self.frame_anomaly_classifier,
            self.frame_text_projection,
        ]
        for module in always_train_modules:
            for parameter in module.parameters():
                parameter.requires_grad = True
                yield parameter
        self.event_class_queries.requires_grad = True
        self.event_class_bias.requires_grad = True
        self.segment_evidence_weights.requires_grad = True
        self.segment_evidence_bias.requires_grad = True
        self.segment_evidence_gate_logits.requires_grad = True
        self.text_prototype_delta.requires_grad = bool(
            self.use_text_prototype_adapter and self.train_text_prototype_adapter
        )
        yield self.event_class_queries
        yield self.event_class_bias
        yield self.segment_evidence_weights
        yield self.segment_evidence_bias
        yield self.segment_evidence_gate_logits
        if self.text_prototype_delta.requires_grad:
            yield self.text_prototype_delta

    def _init_frame_score_fusion(self):
        """Start from anomaly logits, then let training learn auxiliary evidence weights."""
        with torch.no_grad():
            self.frame_score_fusion.weight.zero_()
            self.frame_score_fusion.bias.zero_()
            self.frame_score_fusion.weight[0, 0] = 1.0

    def offload_frozen_encoders(self):
        """Move frozen CLIP encoders off GPU after all training inputs are cached."""
        self.image_encoder.model.to("cpu")
        self.text_encoder.model.to("cpu")
        self.text_encoder.device = torch.device("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def save_checkpoint(self, path: str, extra: Optional[Dict] = None):
        frozen_prefixes = ("image_encoder.model.", "text_encoder.model.")
        model_state = {
            name: value
            for name, value in self.state_dict().items()
            if not name.startswith(frozen_prefixes)
        }
        payload = {
            "model_state": model_state,
            "frozen_clip_backbone_omitted": True,
            "class_names": self.class_names,
            "clip_model": self.clip_model,
            "threshold": self.threshold,
            "decision_threshold": self.decision_threshold,
            "frame_threshold": self.frame_threshold,
            "use_contextual_localization": self.use_contextual_localization,
            "contextual_localization_scale": self.contextual_localization_scale,
            "localization_frame_threshold": self.localization_frame_threshold,
            "segment_score_source": self.segment_score_source,
            "segment_frame_threshold": self.segment_frame_threshold,
            "top_k": self.top_k,
            "local_attention_mode": self.local_attention_mode,
            "local_attention_local_text_weight": self.local_attention_local_text_weight,
            "local_attention_context_residual_weight": self.local_attention_context_residual_weight,
            "local_attention_temperature": self.local_attention_temperature,
            "local_attention_class_prior_temperature": self.local_attention_class_prior_temperature,
            "local_attention_dim": self.local_attention_dim,
            "local_attention_learned_weight": self.local_attention_learned_weight,
            "local_match_max_weight": self.local_match_max_weight,
            "local_match_topk_path_weight": self.local_match_topk_path_weight,
            "patch_tracker_one_to_one": self.patch_tracker_one_to_one,
            "patch_tracker_flow_prior_weight": self.patch_tracker_flow_prior_weight,
            "multiscale_fusion_mode": self.multiscale_fusion_mode,
            "multiscale_residual_max_weight": self.multiscale_residual_max_weight,
            "multiscale_residual_init_weight": self.multiscale_residual_init_weight,
            "multiscale_gate_hidden_dim": self.multiscale_gate_hidden_dim,
            "flow_backend": self.flow_backend,
            "flow_use_local_regions": self.flow_use_local_regions,
            "flow_local_radius_ratio": self.flow_local_radius_ratio,
            "flow_compensate_global_motion": self.flow_compensate_global_motion,
            "flow_use_motion_regions": self.flow_use_motion_regions,
            "flow_motion_region_top_k": self.flow_motion_region_top_k,
            "flow_motion_saliency_percentile": self.flow_motion_saliency_percentile,
            "flow_motion_saliency_min_score": self.flow_motion_saliency_min_score,
            "flow_motion_region_mode": self.flow_motion_region_mode,
            "flow_use_tracking_prior": self.flow_use_tracking_prior,
            "motion_feature_scale": self.motion_feature_scale,
            "behavior_feature_scale": self.behavior_feature_scale,
            "min_segment_length": self.min_segment_length,
            "frame_smoothing_window": self.frame_smoothing_window,
            "segment_merge_gap": self.segment_merge_gap,
            "temporal_attention_window": self.temporal_attention_window,
            "class_threshold": self.class_threshold,
            "max_predicted_classes": self.max_predicted_classes,
            "class_gate_weight": self.class_gate_weight,
            "text_alignment_temperature": self.text_alignment_temperature,
            "class_text_fusion_weight": self.class_text_fusion_weight,
            "clip_class_fusion_weight": self.clip_class_fusion_weight,
            "local_class_fusion_weight": self.local_class_fusion_weight,
            "behavior_class_fusion_weight": self.behavior_class_fusion_weight,
            "dynamic_class_fusion_weight": self.dynamic_class_fusion_weight,
            "event_class_fusion_weight": self.event_class_fusion_weight,
            "event_class_temperature": self.event_class_temperature,
            "segment_class_learned_weight": self.segment_class_learned_weight,
            "segment_class_text_weight": self.segment_class_text_weight,
            "segment_class_clip_weight": self.segment_class_clip_weight,
            "segment_class_local_weight": self.segment_class_local_weight,
            "segment_class_event_weight": self.segment_class_event_weight,
            "segment_class_behavior_weight": self.segment_class_behavior_weight,
            "segment_class_dynamic_weight": self.segment_class_dynamic_weight,
            "segment_class_visual_prototype_weight": self.segment_class_visual_prototype_weight,
            "segment_class_topk_ratio": self.segment_class_topk_ratio,
            "segment_classwise_topk_ratio": self.segment_classwise_topk_ratio,
            "segment_pool_anomaly_topk_weight": self.segment_pool_anomaly_topk_weight,
            "segment_pool_class_topk_weight": self.segment_pool_class_topk_weight,
            "segment_pool_anomaly_attention_weight": self.segment_pool_anomaly_attention_weight,
            "segment_evidence_calibrator_scale": self.segment_evidence_calibrator_scale,
            "use_classwise_evidence_gate": self.use_classwise_evidence_gate,
            "use_cross_class_evidence_calibrator": self.use_cross_class_evidence_calibrator,
            "cross_class_evidence_calibrator_scale": self.cross_class_evidence_calibrator_scale,
            "frame_score_fusion_alpha": self.frame_score_fusion_alpha,
            "frame_score_source": self.frame_score_source,
            "frame_residual_scale": self.frame_residual_scale,
            "frame_clip_prior_weight": self.frame_clip_prior_weight,
            "frame_peak_sharpening_weight": self.frame_peak_sharpening_weight,
            "frame_peak_sharpening_quantile": self.frame_peak_sharpening_quantile,
            "frame_peak_sharpening_temperature": self.frame_peak_sharpening_temperature,
            "frame_peak_min_scale": self.frame_peak_min_scale,
            "class_logit_adjustment_strength": self.class_logit_adjustment_strength,
            "class_logit_prior_bias": self.class_logit_prior_bias.detach().cpu(),
            "use_domain_adapter": self.use_domain_adapter,
            "domain_adapter_bottleneck": self.domain_adapter_bottleneck,
            "domain_adapter_scale": self.domain_adapter_scale,
            "use_clip_lora_adapter": self.use_clip_lora_adapter,
            "clip_lora_rank": self.clip_lora_rank,
            "clip_lora_scale": self.clip_lora_scale,
            "clip_lora_dropout": self.clip_lora_dropout,
            "use_text_lora_adapter": self.use_text_lora_adapter,
            "text_lora_rank": self.text_lora_rank,
            "text_lora_scale": self.text_lora_scale,
            "frame_clip_prior_source": self.frame_clip_prior_source,
            "use_text_prototype_adapter": self.use_text_prototype_adapter,
            "text_prototype_scale": self.text_prototype_scale,
            "ablations": self.ablations,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load_checkpoint(self, path: str, strict: bool = False):
        checkpoint = torch.load(path, map_location=self.runtime_device)
        state = checkpoint.get("model_state", checkpoint)
        has_event_class_head = isinstance(state, dict) and "event_class_queries" in state
        if isinstance(state, dict) and "segment_evidence_weights" in state:
            saved_weights = state["segment_evidence_weights"]
            if (
                saved_weights.dim() == 2
                and saved_weights.shape[0] == self.segment_evidence_weights.shape[0]
                and saved_weights.shape[1] < self.segment_evidence_weights.shape[1]
            ):
                migrated = self.segment_evidence_weights.detach().clone()
                migrated[:, : saved_weights.shape[1]] = saved_weights
                state["segment_evidence_weights"] = migrated
        backbone_omitted = bool(
            isinstance(checkpoint, dict)
            and checkpoint.get("frozen_clip_backbone_omitted", False)
        )
        self.load_state_dict(state, strict=(strict and not backbone_omitted))
        if isinstance(checkpoint, dict) and "decision_threshold" in checkpoint:
            self.decision_threshold = float(checkpoint["decision_threshold"])
        if isinstance(checkpoint, dict) and "frame_threshold" in checkpoint:
            self.frame_threshold = float(checkpoint["frame_threshold"])
        if isinstance(checkpoint, dict) and "use_contextual_localization" in checkpoint:
            self.use_contextual_localization = bool(
                checkpoint["use_contextual_localization"]
            )
        if isinstance(checkpoint, dict) and "contextual_localization_scale" in checkpoint:
            self.contextual_localization_scale = max(
                0.0, float(checkpoint["contextual_localization_scale"])
            )
        if isinstance(checkpoint, dict) and "localization_frame_threshold" in checkpoint:
            self.localization_frame_threshold = float(
                checkpoint["localization_frame_threshold"]
            )
        if isinstance(checkpoint, dict) and "segment_score_source" in checkpoint:
            self.segment_score_source = str(checkpoint["segment_score_source"] or "postprocessed").strip().lower()
        if isinstance(checkpoint, dict) and "segment_frame_threshold" in checkpoint:
            value = checkpoint["segment_frame_threshold"]
            self.segment_frame_threshold = None if value is None else float(value)
        if isinstance(checkpoint, dict) and "class_threshold" in checkpoint:
            self.class_threshold = float(checkpoint["class_threshold"])
        if isinstance(checkpoint, dict) and "max_predicted_classes" in checkpoint:
            self.max_predicted_classes = max(1, int(checkpoint["max_predicted_classes"]))
        if isinstance(checkpoint, dict) and "class_gate_weight" in checkpoint:
            self.class_gate_weight = max(0.0, min(float(checkpoint["class_gate_weight"]), 1.0))
        if isinstance(checkpoint, dict) and "text_alignment_temperature" in checkpoint:
            self.text_alignment_temperature = max(float(checkpoint["text_alignment_temperature"]), 1e-4)
        if isinstance(checkpoint, dict) and "class_text_fusion_weight" in checkpoint:
            self.class_text_fusion_weight = max(0.0, float(checkpoint["class_text_fusion_weight"]))
        if isinstance(checkpoint, dict) and "clip_class_fusion_weight" in checkpoint:
            self.clip_class_fusion_weight = max(0.0, float(checkpoint["clip_class_fusion_weight"]))
        if isinstance(checkpoint, dict) and "local_class_fusion_weight" in checkpoint:
            self.local_class_fusion_weight = max(0.0, float(checkpoint["local_class_fusion_weight"]))
        if isinstance(checkpoint, dict) and "behavior_class_fusion_weight" in checkpoint:
            self.behavior_class_fusion_weight = max(0.0, float(checkpoint["behavior_class_fusion_weight"]))
        if isinstance(checkpoint, dict) and "dynamic_class_fusion_weight" in checkpoint:
            self.dynamic_class_fusion_weight = max(0.0, float(checkpoint["dynamic_class_fusion_weight"]))
        if isinstance(checkpoint, dict) and "event_class_fusion_weight" in checkpoint:
            self.event_class_fusion_weight = max(0.0, float(checkpoint["event_class_fusion_weight"]))
        if isinstance(checkpoint, dict) and "frame_score_fusion_alpha" in checkpoint:
            self.frame_score_fusion_alpha = max(0.0, min(float(checkpoint["frame_score_fusion_alpha"]), 1.0))
        if isinstance(checkpoint, dict) and "frame_score_source" in checkpoint:
            self.frame_score_source = str(checkpoint["frame_score_source"] or "learned").strip().lower()
        if isinstance(checkpoint, dict) and "frame_residual_scale" in checkpoint:
            self.frame_residual_scale = max(0.0, float(checkpoint["frame_residual_scale"]))
        if isinstance(checkpoint, dict) and "frame_clip_prior_weight" in checkpoint:
            self.frame_clip_prior_weight = max(0.0, min(float(checkpoint["frame_clip_prior_weight"]), 1.0))
        if isinstance(checkpoint, dict) and "flow_use_local_regions" in checkpoint:
            self.flow_use_local_regions = bool(checkpoint["flow_use_local_regions"])
            self.flow_encoder.use_local_regions = self.flow_use_local_regions
        if isinstance(checkpoint, dict) and "flow_local_radius_ratio" in checkpoint:
            self.flow_local_radius_ratio = max(float(checkpoint["flow_local_radius_ratio"]), 1e-4)
            self.flow_encoder.local_radius_ratio = self.flow_local_radius_ratio
        if isinstance(checkpoint, dict) and "flow_compensate_global_motion" in checkpoint:
            self.flow_compensate_global_motion = bool(checkpoint["flow_compensate_global_motion"])
            self.flow_encoder.compensate_global_motion = self.flow_compensate_global_motion
        if isinstance(checkpoint, dict) and "flow_use_motion_regions" in checkpoint:
            self.flow_use_motion_regions = bool(checkpoint["flow_use_motion_regions"])
            self.flow_encoder.use_motion_regions = self.flow_use_motion_regions
        if isinstance(checkpoint, dict) and "flow_motion_region_top_k" in checkpoint:
            self.flow_motion_region_top_k = max(0, int(checkpoint["flow_motion_region_top_k"]))
            self.flow_encoder.motion_region_top_k = self.flow_motion_region_top_k
        if isinstance(checkpoint, dict) and "flow_motion_saliency_percentile" in checkpoint:
            self.flow_motion_saliency_percentile = max(
                50.0,
                min(float(checkpoint["flow_motion_saliency_percentile"]), 99.9),
            )
            self.flow_encoder.motion_saliency_percentile = self.flow_motion_saliency_percentile
        if isinstance(checkpoint, dict) and "flow_motion_saliency_min_score" in checkpoint:
            self.flow_motion_saliency_min_score = max(
                0.0,
                min(float(checkpoint["flow_motion_saliency_min_score"]), 1.0),
            )
            self.flow_encoder.motion_saliency_min_score = self.flow_motion_saliency_min_score
        if isinstance(checkpoint, dict) and "flow_motion_region_mode" in checkpoint:
            self.flow_motion_region_mode = str(
                checkpoint["flow_motion_region_mode"] or "prefer_motion"
            ).strip().lower()
            self.flow_encoder.motion_region_mode = self.flow_motion_region_mode
        if isinstance(checkpoint, dict) and "flow_use_tracking_prior" in checkpoint:
            self.flow_use_tracking_prior = bool(checkpoint["flow_use_tracking_prior"])
        if isinstance(checkpoint, dict) and "patch_tracker_flow_prior_weight" in checkpoint:
            self.patch_tracker_flow_prior_weight = max(
                0.0,
                min(float(checkpoint["patch_tracker_flow_prior_weight"]), 1.0),
            )
            self.patch_tracker.flow_prior_weight = self.patch_tracker_flow_prior_weight
        if isinstance(checkpoint, dict) and "motion_feature_scale" in checkpoint:
            self.motion_feature_scale = max(0.0, float(checkpoint["motion_feature_scale"]))
        if isinstance(checkpoint, dict) and "behavior_feature_scale" in checkpoint:
            self.behavior_feature_scale = max(0.0, float(checkpoint["behavior_feature_scale"]))
        if isinstance(checkpoint, dict) and "local_attention_mode" in checkpoint:
            self.local_attention_mode = str(checkpoint["local_attention_mode"] or "global_context").strip().lower()
            self.local_attention.mode = self.local_attention_mode
        if isinstance(checkpoint, dict) and "local_attention_local_text_weight" in checkpoint:
            self.local_attention_local_text_weight = max(
                0.0,
                float(checkpoint["local_attention_local_text_weight"]),
            )
            self.local_attention.local_text_weight = self.local_attention_local_text_weight
        if isinstance(checkpoint, dict) and "local_attention_context_residual_weight" in checkpoint:
            self.local_attention_context_residual_weight = max(
                0.0,
                float(checkpoint["local_attention_context_residual_weight"]),
            )
            self.local_attention.context_residual_weight = (
                self.local_attention_context_residual_weight
            )
        if isinstance(checkpoint, dict) and "local_attention_temperature" in checkpoint:
            self.local_attention_temperature = max(
                float(checkpoint["local_attention_temperature"]),
                1e-4,
            )
            self.local_attention.temperature = self.local_attention_temperature
        if isinstance(checkpoint, dict) and "local_attention_class_prior_temperature" in checkpoint:
            self.local_attention_class_prior_temperature = max(
                float(checkpoint["local_attention_class_prior_temperature"]),
                1e-4,
            )
            self.local_attention.class_prior_temperature = (
                self.local_attention_class_prior_temperature
            )
        if isinstance(checkpoint, dict) and "local_attention_learned_weight" in checkpoint:
            self.local_attention_learned_weight = max(
                float(checkpoint["local_attention_learned_weight"]),
                0.0,
            )
            self.local_attention.learned_weight = self.local_attention_learned_weight
        if isinstance(checkpoint, dict) and "local_match_max_weight" in checkpoint:
            self.local_match_max_weight = min(
                max(float(checkpoint["local_match_max_weight"]), 0.0),
                1.0,
            )
        if isinstance(checkpoint, dict) and "local_match_topk_path_weight" in checkpoint:
            self.local_match_topk_path_weight = min(
                max(float(checkpoint["local_match_topk_path_weight"]), 0.0),
                1.0,
            )
        if isinstance(checkpoint, dict) and "event_class_temperature" in checkpoint:
            self.event_class_temperature = max(float(checkpoint["event_class_temperature"]), 1e-4)
        for name in (
            "segment_class_learned_weight",
            "segment_class_text_weight",
            "segment_class_clip_weight",
            "segment_class_local_weight",
            "segment_class_event_weight",
            "segment_class_behavior_weight",
            "segment_class_dynamic_weight",
            "segment_class_visual_prototype_weight",
        ):
            if isinstance(checkpoint, dict) and name in checkpoint:
                setattr(self, name, max(0.0, float(checkpoint[name])))
        if isinstance(checkpoint, dict) and "segment_class_topk_ratio" in checkpoint:
            self.segment_class_topk_ratio = max(0.01, min(float(checkpoint["segment_class_topk_ratio"]), 1.0))
        if isinstance(checkpoint, dict) and "segment_classwise_topk_ratio" in checkpoint:
            self.segment_classwise_topk_ratio = max(
                0.01,
                min(float(checkpoint["segment_classwise_topk_ratio"]), 1.0),
            )
        for name in (
            "segment_pool_anomaly_topk_weight",
            "segment_pool_class_topk_weight",
            "segment_pool_anomaly_attention_weight",
        ):
            if isinstance(checkpoint, dict) and name in checkpoint:
                setattr(self, name, max(0.0, float(checkpoint[name])))
        if not has_event_class_head:
            self.event_class_fusion_weight = 0.0
            self.segment_class_event_weight = 0.0
        if isinstance(checkpoint, dict) and "class_logit_adjustment_strength" in checkpoint:
            self.class_logit_adjustment_strength = max(0.0, float(checkpoint["class_logit_adjustment_strength"]))
        if isinstance(checkpoint, dict) and "use_classwise_evidence_gate" in checkpoint:
            self.use_classwise_evidence_gate = bool(checkpoint["use_classwise_evidence_gate"])
        if isinstance(checkpoint, dict) and "use_cross_class_evidence_calibrator" in checkpoint:
            self.use_cross_class_evidence_calibrator = bool(
                checkpoint["use_cross_class_evidence_calibrator"]
            )
        if isinstance(checkpoint, dict) and "cross_class_evidence_calibrator_scale" in checkpoint:
            self.cross_class_evidence_calibrator_scale = max(
                0.0,
                float(checkpoint["cross_class_evidence_calibrator_scale"]),
            )
        if isinstance(checkpoint, dict) and "class_logit_prior_bias" in checkpoint:
            prior_bias = checkpoint["class_logit_prior_bias"].to(self.runtime_device).float()
            if prior_bias.shape == self.class_logit_prior_bias.shape:
                self.class_logit_prior_bias.copy_(prior_bias)
        if isinstance(checkpoint, dict) and "use_domain_adapter" in checkpoint:
            self.use_domain_adapter = bool(checkpoint["use_domain_adapter"])
        if isinstance(checkpoint, dict) and "use_clip_lora_adapter" in checkpoint:
            self.use_clip_lora_adapter = bool(checkpoint["use_clip_lora_adapter"])
        if isinstance(checkpoint, dict) and "use_text_lora_adapter" in checkpoint:
            self.use_text_lora_adapter = bool(checkpoint["use_text_lora_adapter"])
        if isinstance(checkpoint, dict) and "frame_clip_prior_source" in checkpoint:
            self.frame_clip_prior_source = str(checkpoint["frame_clip_prior_source"]).strip().lower()
        if isinstance(checkpoint, dict) and "use_text_prototype_adapter" in checkpoint:
            self.use_text_prototype_adapter = bool(checkpoint["use_text_prototype_adapter"])
        if isinstance(checkpoint, dict) and "text_prototype_scale" in checkpoint:
            self.text_prototype_scale = max(0.0, float(checkpoint["text_prototype_scale"]))
        return checkpoint

    def set_class_logit_prior_from_counts(self, counts, strength: Optional[float] = None):
        """Set a centered long-tail correction from training-set abnormal class counts."""
        if strength is not None:
            self.class_logit_adjustment_strength = max(0.0, float(strength))
        counts = torch.as_tensor(counts, dtype=torch.float32, device=self.runtime_device)
        if counts.numel() != self.class_logit_prior_bias.numel():
            raise ValueError(
                f"expected {self.class_logit_prior_bias.numel()} class counts, got {counts.numel()}"
            )
        prior = (counts + 1.0) / (counts.sum() + float(counts.numel()))
        log_prior = torch.log(prior.clamp_min(1e-6))
        centered_log_prior = log_prior - log_prior.mean()
        self.class_logit_prior_bias.copy_(-self.class_logit_adjustment_strength * centered_log_prior)

    @torch.no_grad()
    def set_visual_class_prototypes(
        self,
        prototypes: torch.Tensor,
        valid_mask: torch.Tensor,
    ):
        prototypes = prototypes.to(
            self.visual_class_prototypes.device,
            dtype=self.visual_class_prototypes.dtype,
        )
        valid_mask = valid_mask.to(
            self.visual_class_prototype_valid.device,
            dtype=torch.bool,
        )
        if prototypes.shape != self.visual_class_prototypes.shape:
            raise ValueError(
                f"visual prototype shape mismatch: {tuple(prototypes.shape)} "
                f"!= {tuple(self.visual_class_prototypes.shape)}"
            )
        self.visual_class_prototypes.copy_(F.normalize(prototypes, dim=-1))
        self.visual_class_prototype_valid.copy_(valid_mask)

    @torch.no_grad()
    def set_visual_class_prototype_bank(
        self,
        prototypes: torch.Tensor,
        valid_mask: torch.Tensor,
    ):
        prototypes = prototypes.to(
            self.visual_class_prototype_bank.device,
            dtype=self.visual_class_prototype_bank.dtype,
        )
        valid_mask = valid_mask.to(
            self.visual_class_prototype_bank_valid.device,
            dtype=torch.bool,
        )
        if prototypes.shape != self.visual_class_prototype_bank.shape:
            raise ValueError(
                f"visual prototype bank shape mismatch: {tuple(prototypes.shape)} "
                f"!= {tuple(self.visual_class_prototype_bank.shape)}"
            )
        normalized = F.normalize(prototypes, dim=-1)
        normalized[~valid_mask] = 0.0
        self.visual_class_prototype_bank.copy_(normalized)
        self.visual_class_prototype_bank_valid.copy_(valid_mask)

    @torch.no_grad()
    def predict(self, frame_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Run event-level anomaly detection for one extracted-frame directory."""
        dataset = FrameDataset(frame_dir)
        frame_records = [dataset[i] for i in range(len(dataset))]
        images = [record["image"] for record in frame_records]

        features = self.encode_video(images, cache_key={"frame_dir": str(frame_dir), "num_frames": len(images)})
        text_outputs = self._get_text_outputs()
        global_text_features = text_outputs["global_text_features"]

        similarity = self.screening.compute_scores(features["global_features"], global_text_features)
        clip_result_df = self.screening.build_frame_results(frame_records, similarity)
        cached_inputs = self.prepare_training_inputs(frame_dir)
        fused_features, auxiliary = self._build_fused_from_cached_inputs(cached_inputs)
        temporal_outputs, anomaly_logits, class_logits = self._classify_sequence(fused_features.float())
        text_alignment_logits = self._compute_text_alignment_logits(
            temporal_outputs["frame_level_temporal_features"],
        )
        event_class_logits = self._compute_event_class_logits(
            temporal_outputs["frame_level_temporal_features"],
        )
        fused_class_logits = self._fuse_class_logits(
            class_logits,
            text_alignment_logits,
            auxiliary,
            event_class_logits=event_class_logits,
        )
        raw_frame_scores = self._compute_frame_scores(
            anomaly_logits,
            fused_class_logits,
            text_alignment_logits=text_alignment_logits,
            auxiliary=auxiliary,
        )
        localization_logits = self._compute_contextual_localization_logits(
            temporal_outputs["frame_level_temporal_features"], anomaly_logits
        )
        localization_frame_scores = self._smooth_frame_scores(
            torch.sigmoid(localization_logits.float()),
            window=self.localization_smoothing_window,
        )
        boundary_frame_scores = (
            localization_frame_scores
            if self.use_contextual_localization
            else self._smooth_frame_scores(
                raw_frame_scores, window=self.localization_smoothing_window
            )
        )
        frame_scores = self._postprocess_frame_scores(raw_frame_scores)
        if self.segment_score_source not in {"pre_sharpened", "smoothed", "boundary"}:
            boundary_frame_scores = frame_scores
        boundary_threshold = (
            self.localization_frame_threshold
            if self.use_contextual_localization
            else self.frame_threshold
        )
        if self.segment_frame_threshold is not None:
            boundary_threshold = float(self.segment_frame_threshold)
        temporal_frame_scores = torch.sigmoid(anomaly_logits.float())
        reference_clip_logits = auxiliary.get("reference_clip_class_scores")
        if isinstance(reference_clip_logits, torch.Tensor) and reference_clip_logits.numel() > 0:
            reference_clip_frame_scores = torch.sigmoid(
                reference_clip_logits.float().max(dim=-1).values
            )
        else:
            reference_clip_frame_scores = temporal_frame_scores
        frame_class_probs = torch.sigmoid(fused_class_logits)

        result_rows = []
        for index, record in enumerate(frame_records):
            score = float(frame_scores[index].item())
            raw_pred_class = self._format_multilabel_prediction(frame_class_probs[index])
            boundary_score = float(boundary_frame_scores[index].item())
            is_candidate = boundary_score >= boundary_threshold
            clip_row = clip_result_df.iloc[index]
            result_rows.append(
                {
                    "frame_id": int(record["frame_id"]),
                    "image_path": record["image_path"],
                    "pred_class": raw_pred_class if is_candidate else "normal",
                    "raw_pred_class": raw_pred_class,
                    "frame_class_scores": self._format_class_score_text(frame_class_probs[index]),
                    "raw_frame_score": float(raw_frame_scores[index].item()),
                    "anomaly_score": score,
                    "localization_score": float(localization_frame_scores[index].item()),
                    "segment_score": boundary_score,
                    "is_candidate": bool(is_candidate),
                    "frame_threshold": boundary_threshold,
                    "clip_anomaly_score": float(clip_row["anomaly_score"]),
                    "clip_pred_class": str(clip_row["raw_pred_class"]),
                    "clip_is_candidate": bool(clip_row["is_candidate"]),
                }
            )
        result_df = pd.DataFrame(result_rows)
        segment_df = self.screening.merge_candidate_segments(result_df)
        segment_df = self._decode_temporal_proposals(result_df, segment_df)
        event_df = self.refine_candidate_segments(images, result_df, segment_df, features, text_outputs)
        return result_df, segment_df, event_df

    @torch.no_grad()
    def encode_video(self, images: List, cache_key: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        def compute():
            return self.image_encoder.encode_images_with_patches(images, batch_size=self.batch_size)

        if cache_key is None:
            return compute()
        cache_key = {
            **cache_key,
            "clip_model": self.clip_model,
            "pyramid_layers": str(self.image_encoder.pyramid_layers),
        }
        return self.feature_cache.get_or_compute(cache_key, compute)

    def forward_training(
        self,
        frame_dir: str,
        label_index: Optional[int] = None,
        class_targets: Optional[torch.Tensor] = None,
        labeled_class_segments: Optional[List[Tuple[int, int, int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return differentiable frame/event scores for weakly supervised training."""
        cached_inputs = self.prepare_training_inputs(frame_dir)
        fused_features, auxiliary = self._build_fused_from_cached_inputs(cached_inputs)
        temporal_outputs, anomaly_logits, class_logits = self._classify_sequence(fused_features.float())
        text_alignment_logits = self._compute_text_alignment_logits(
            temporal_outputs["frame_level_temporal_features"],
        )
        event_class_logits = self._compute_event_class_logits(
            temporal_outputs["frame_level_temporal_features"],
        )
        fused_class_logits = self._fuse_class_logits(
            class_logits,
            text_alignment_logits,
            auxiliary,
            event_class_logits=event_class_logits,
        )
        frame_scores = self._compute_frame_scores(
            anomaly_logits,
            fused_class_logits,
            text_alignment_logits=text_alignment_logits,
            auxiliary=auxiliary,
        )
        base_frame_scores = torch.sigmoid(anomaly_logits.float())
        localization_logits = self._compute_contextual_localization_logits(
            temporal_outputs["frame_level_temporal_features"], anomaly_logits
        )
        event_score = temporal_outputs["event_score"].squeeze().float()
        output = {
            "frame_scores": frame_scores,
            "base_frame_scores": base_frame_scores,
            "event_score": event_score,
            "anomaly_logits": anomaly_logits,
            "class_logits": fused_class_logits,
            "event_class_logits": event_class_logits,
            "segment_class_logits": self._aggregate_segment_class_logits(
                fused_class_logits,
                frame_scores=frame_scores,
                event_class_logits=event_class_logits,
                text_alignment_logits=text_alignment_logits,
                auxiliary=auxiliary,
            ),
            "labeled_segment_class_outputs": self._aggregate_labeled_segment_classes(
                fused_class_logits,
                frame_scores,
                text_alignment_logits,
                temporal_outputs["frame_level_temporal_features"],
                auxiliary,
                labeled_class_segments,
            ),
            "raw_class_logits": class_logits,
            "text_alignment_logits": text_alignment_logits,
            "label_index": label_index,
            "class_targets": class_targets,
            "labeled_class_segments": labeled_class_segments,
            "local_match_score": auxiliary["local_match_score"],
            "local_class_scores": auxiliary["local_class_scores"],
            "attention_equivariance_loss": auxiliary["attention_equivariance_loss"],
            "attention_position_distribution": auxiliary["attention_position_distribution"],
            "motion_confidence": auxiliary["motion_confidence"],
            "behavior_logits": auxiliary["behavior_logits"],
            "frame_behavior_logits": auxiliary["frame_behavior_logits"],
            "dynamic_class_logits": auxiliary["dynamic_class_logits"],
        }
        if self.use_contextual_localization:
            output["localization_logits"] = localization_logits
            output["localization_frame_scores"] = torch.sigmoid(
                localization_logits.float()
            )
        return output

    def forward_training_batch(
        self,
        frame_dirs: List[str],
        label_indices: List[Optional[int]],
        class_targets: Optional[List[Optional[torch.Tensor]]] = None,
        labeled_class_segments: Optional[List[Optional[List[Tuple[int, int, int]]]]] = None,
        compute_attention_equivariance: bool = True,
    ) -> List[Dict[str, torch.Tensor]]:
        """Run variable-length videos as one padded training batch."""
        fused_sequences = []
        auxiliaries = []
        lengths = []
        for frame_dir in frame_dirs:
            cached_inputs = self.prepare_training_inputs(frame_dir)
            fused_features, auxiliary = self._build_fused_from_cached_inputs(
                cached_inputs,
                compute_attention_equivariance=compute_attention_equivariance,
            )
            fused_sequences.append(fused_features)
            auxiliaries.append(auxiliary)
            lengths.append(fused_features.shape[0])

        max_length = max(lengths)
        feature_dim = fused_sequences[0].shape[-1]
        batch_features = torch.zeros(
            len(fused_sequences),
            max_length,
            feature_dim,
            dtype=fused_sequences[0].dtype,
            device=self.runtime_device,
        )
        padding_mask = torch.ones(
            len(fused_sequences),
            max_length,
            dtype=torch.bool,
            device=self.runtime_device,
        )
        for index, sequence in enumerate(fused_sequences):
            length = lengths[index]
            batch_features[index, :length] = sequence
            padding_mask[index, :length] = False

        temporal_outputs, batch_anomaly_logits, batch_logits = self._classify_sequence(
            batch_features.float(),
            padding_mask=padding_mask,
        )
        outputs = []
        for index, length in enumerate(lengths):
            class_logits = batch_logits[index, :length]
            anomaly_logits = batch_anomaly_logits[index, :length]
            text_alignment_logits = self._compute_text_alignment_logits(
                temporal_outputs["frame_level_temporal_features"][index, :length],
            )
            event_class_logits = self._compute_event_class_logits(
                temporal_outputs["frame_level_temporal_features"][index, :length],
            )
            fused_class_logits = self._fuse_class_logits(
                class_logits,
                text_alignment_logits,
                auxiliaries[index],
                event_class_logits=event_class_logits,
            )
            frame_scores = self._compute_frame_scores(
                anomaly_logits,
                fused_class_logits,
                text_alignment_logits=text_alignment_logits,
                auxiliary=auxiliaries[index],
            )
            localization_logits = self._compute_contextual_localization_logits(
                temporal_outputs["frame_level_temporal_features"][index, :length],
                anomaly_logits,
            )
            output = {
                    "frame_scores": frame_scores,
                    "base_frame_scores": torch.sigmoid(anomaly_logits.float()),
                    "event_score": temporal_outputs["event_score"][index].squeeze().float(),
                    "anomaly_logits": anomaly_logits,
                    "class_logits": fused_class_logits,
                    "event_class_logits": event_class_logits,
                    "segment_class_logits": self._aggregate_segment_class_logits(
                        fused_class_logits,
                        frame_scores=frame_scores,
                        event_class_logits=event_class_logits,
                        text_alignment_logits=text_alignment_logits,
                        auxiliary=auxiliaries[index],
                    ),
                    "labeled_segment_class_outputs": self._aggregate_labeled_segment_classes(
                        fused_class_logits,
                        frame_scores,
                        text_alignment_logits,
                        temporal_outputs["frame_level_temporal_features"][index, :length],
                        auxiliaries[index],
                        labeled_class_segments[index] if labeled_class_segments else None,
                    ),
                    "raw_class_logits": class_logits,
                    "text_alignment_logits": text_alignment_logits,
                    "label_index": label_indices[index],
                    "class_targets": class_targets[index] if class_targets else None,
                    "labeled_class_segments": labeled_class_segments[index] if labeled_class_segments else None,
                    "local_match_score": auxiliaries[index]["local_match_score"],
                    "local_class_scores": auxiliaries[index]["local_class_scores"],
                    "attention_equivariance_loss": auxiliaries[index]["attention_equivariance_loss"],
                    "attention_position_distribution": auxiliaries[index]["attention_position_distribution"],
                    "motion_confidence": auxiliaries[index]["motion_confidence"],
                    "behavior_logits": auxiliaries[index]["behavior_logits"],
                    "frame_behavior_logits": auxiliaries[index]["frame_behavior_logits"],
                    "dynamic_class_logits": auxiliaries[index]["dynamic_class_logits"],
                }
            if self.use_contextual_localization:
                output["localization_logits"] = localization_logits
                output["localization_frame_scores"] = torch.sigmoid(
                    localization_logits.float()
                )
            outputs.append(output)
        return outputs

    @torch.no_grad()
    def score_video(self, frame_dir: str) -> Dict[str, object]:
        """Score a full video without candidate-threshold gating."""
        cached_inputs = self.prepare_training_inputs(frame_dir)
        fused_features, auxiliary = self._build_fused_from_cached_inputs(cached_inputs)
        normal_clip_similarity = auxiliary["normal_clip_similarity"]
        temporal_outputs, anomaly_logits, class_logits = self._classify_sequence(fused_features.float())
        text_alignment_logits = self._compute_text_alignment_logits(
            temporal_outputs["frame_level_temporal_features"],
        )
        event_class_logits = self._compute_event_class_logits(
            temporal_outputs["frame_level_temporal_features"],
        )
        fused_class_logits = self._fuse_class_logits(
            class_logits,
            text_alignment_logits,
            auxiliary,
            event_class_logits=event_class_logits,
        )
        raw_frame_scores = self._compute_frame_scores(
            anomaly_logits,
            fused_class_logits,
            text_alignment_logits=text_alignment_logits,
            auxiliary=auxiliary,
        )
        configured_prior_weight = self.frame_clip_prior_weight
        self.frame_clip_prior_weight = 0.0
        try:
            frame_scores_without_clip_prior = self._compute_frame_scores(
                anomaly_logits,
                fused_class_logits,
                text_alignment_logits=text_alignment_logits,
                auxiliary=auxiliary,
            )
        finally:
            self.frame_clip_prior_weight = configured_prior_weight
        frame_scores = self._postprocess_frame_scores(raw_frame_scores)
        localization_logits = self._compute_contextual_localization_logits(
            temporal_outputs["frame_level_temporal_features"], anomaly_logits
        )
        localization_frame_scores = self._smooth_frame_scores(
            torch.sigmoid(localization_logits.float()),
            window=self.localization_smoothing_window,
        )
        temporal_frame_scores = torch.sigmoid(anomaly_logits.float())
        reference_clip_logits = auxiliary.get("reference_clip_class_scores")
        if isinstance(reference_clip_logits, torch.Tensor) and reference_clip_logits.numel() > 0:
            reference_clip_frame_scores = torch.sigmoid(
                reference_clip_logits.float().max(dim=-1).values
            )
        else:
            reference_clip_frame_scores = temporal_frame_scores
        segment_class_logits = self._aggregate_segment_class_logits(
            fused_class_logits,
            frame_scores=frame_scores,
            event_class_logits=event_class_logits,
            text_alignment_logits=text_alignment_logits,
            auxiliary=auxiliary,
        )
        class_probs = torch.sigmoid(segment_class_logits)
        video_score = float(max(frame_scores.max().item(), temporal_outputs["event_score"].item()))
        raw_pred_class = self._format_multilabel_prediction(class_probs)
        pred_class = raw_pred_class if video_score >= self.decision_threshold else "normal"
        return {
            "video_score": video_score,
            "pred_class": pred_class,
            "raw_pred_class": raw_pred_class,
            "decision_threshold": self.decision_threshold,
            "frame_scores": frame_scores.detach().cpu(),
            "localization_frame_scores": localization_frame_scores.detach().cpu(),
            "raw_frame_scores": raw_frame_scores.detach().cpu(),
            "frame_scores_without_clip_prior": frame_scores_without_clip_prior.detach().cpu(),
            "temporal_frame_scores": temporal_frame_scores.detach().cpu(),
            "reference_clip_frame_scores": reference_clip_frame_scores.detach().cpu(),
            "normal_clip_similarity": normal_clip_similarity.detach().cpu(),
            "temporal_event_score": float(temporal_outputs["event_score"].max().item()),
            "frame_class_scores": torch.sigmoid(fused_class_logits).detach().cpu(),
            "class_probs": class_probs.detach().cpu(),
            "class_scores": self._class_score_dict(class_probs),
            "event_class_scores": self._class_score_dict(class_probs),
        }

    def _smooth_frame_scores(
        self, frame_scores: torch.Tensor, window: int | None = None
    ) -> torch.Tensor:
        window = self.frame_smoothing_window if window is None else int(window)
        if window <= 1 or frame_scores.numel() <= 1:
            return frame_scores
        window = min(window, int(frame_scores.numel()))
        if window % 2 == 0:
            window = max(1, window - 1)
        return F.avg_pool1d(
            frame_scores.view(1, 1, -1),
            kernel_size=window,
            stride=1,
            padding=window // 2,
            count_include_pad=False,
        ).view(-1)

    def _compute_contextual_localization_logits(
        self,
        temporal_features: torch.Tensor,
        anomaly_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Predict frame localization after removing video-shared context."""
        if not self.use_contextual_localization:
            return anomaly_logits.float()
        features = temporal_features.float()
        context = features.mean(dim=-2, keepdim=True)
        relative_features = features - context
        residual = self.contextual_localization_head(relative_features).squeeze(-1)
        return anomaly_logits.float() + self.contextual_localization_scale * residual

    def _postprocess_frame_scores(self, frame_scores: torch.Tensor) -> torch.Tensor:
        smoothed = self._smooth_frame_scores(frame_scores)
        if self.frame_peak_sharpening_weight <= 0 or smoothed.numel() <= 2:
            return smoothed
        sharpened = self._sharpen_frame_score_peaks(smoothed)
        weight = self.frame_peak_sharpening_weight
        return (1.0 - weight) * smoothed + weight * sharpened

    def _sharpen_frame_score_peaks(self, frame_scores: torch.Tensor) -> torch.Tensor:
        values = frame_scores.float()
        threshold = torch.quantile(values.detach(), self.frame_peak_sharpening_quantile)
        low = torch.quantile(values.detach(), 0.10)
        high = torch.quantile(values.detach(), 0.90)
        spread = (high - low).abs().clamp_min(0.03)
        contrast = torch.sigmoid(
            self.frame_peak_sharpening_temperature * (values - threshold) / spread
        )
        scale = self.frame_peak_min_scale + (1.0 - self.frame_peak_min_scale) * contrast
        return (values * scale).clamp(0.0, 1.0)

    def _decode_temporal_proposals(
        self,
        result_df: pd.DataFrame,
        base_segments: pd.DataFrame,
    ) -> pd.DataFrame:
        if self.segment_proposal_mode not in {
            "multi_threshold",
            "multithreshold",
            "multi",
            "adaptive",
        }:
            return base_segments
        score_column = (
            "localization_score"
            if self.use_contextual_localization
            and "localization_score" in result_df.columns
            else "anomaly_score"
        )
        if result_df.empty or score_column not in result_df.columns:
            return base_segments
        scores = [float(value) for value in result_df[score_column].tolist()]
        if not scores:
            return base_segments
        score_min = min(scores)
        score_max = max(scores)
        # Relative thresholds are meaningful only after the absolute detector
        # has found anomaly evidence. This prevents every normal video from
        # producing a high-ranked relative proposal by construction.
        proposal_threshold = (
            self.localization_frame_threshold
            if self.use_contextual_localization
            else self.frame_threshold
        )
        if score_max + 1e-8 < float(proposal_threshold):
            return base_segments
        if score_max - score_min <= 1e-8:
            return base_segments

        proposals = []
        if base_segments is not None and not base_segments.empty:
            proposals.extend(base_segments.to_dict("records"))

        thresholds = {float(proposal_threshold)}
        for relative in self.segment_proposal_relative_thresholds:
            thresholds.add(score_min + relative * (score_max - score_min))

        frame_ids = [int(value) for value in result_df["frame_id"].tolist()]
        pred_classes = (
            result_df["raw_pred_class"].tolist()
            if "raw_pred_class" in result_df.columns
            else result_df.get("pred_class", pd.Series(["unknown"] * len(result_df))).tolist()
        )
        for threshold in sorted(thresholds):
            active_indices = [
                index for index, score in enumerate(scores) if score + 1e-8 >= threshold
            ]
            for start_index, end_index in self._merge_index_runs(active_indices, self.segment_merge_gap):
                start_frame = frame_ids[start_index]
                end_frame = frame_ids[end_index]
                length = int(end_frame - start_frame + 1)
                if length < self.min_segment_length:
                    continue
                segment_scores = scores[start_index : end_index + 1]
                segment_classes = pred_classes[start_index : end_index + 1]
                pred_class = self._majority_label(segment_classes)
                proposals.append(
                    {
                        "segment_id": len(proposals),
                        "start_frame": int(start_frame),
                        "end_frame": int(end_frame),
                        "length": int(length),
                        "pred_class": pred_class,
                        "max_anomaly_score": float(max(segment_scores)),
                        "mean_anomaly_score": float(sum(segment_scores) / len(segment_scores)),
                    }
                )

        if not proposals:
            return base_segments
        proposals = self._nms_temporal_proposals(proposals)
        for index, item in enumerate(proposals):
            item["segment_id"] = index
        return pd.DataFrame(proposals)

    @staticmethod
    def _merge_index_runs(indices: List[int], merge_gap: int) -> List[Tuple[int, int]]:
        if not indices:
            return []
        ordered = sorted(set(int(index) for index in indices))
        runs = []
        start = previous = ordered[0]
        for index in ordered[1:]:
            if index <= previous + max(0, int(merge_gap)) + 1:
                previous = index
                continue
            runs.append((start, previous))
            start = previous = index
        runs.append((start, previous))
        return runs

    def _nms_temporal_proposals(self, proposals: List[Dict[str, object]]) -> List[Dict[str, object]]:
        ordered = sorted(
            proposals,
            key=lambda item: (
                float(item.get("max_anomaly_score", 0.0)),
                float(item.get("mean_anomaly_score", 0.0)),
            ),
            reverse=True,
        )
        kept = []
        for proposal in ordered:
            if all(
                self._proposal_iou(proposal, existing) < self.segment_proposal_nms_iou
                for existing in kept
            ):
                kept.append(proposal)
            if len(kept) >= self.segment_proposal_max_per_video:
                break
        return sorted(kept, key=lambda item: int(item.get("start_frame", 0)))

    @staticmethod
    def _proposal_iou(first: Dict[str, object], second: Dict[str, object]) -> float:
        first_start = int(first.get("start_frame", 0))
        first_end = int(first.get("end_frame", first_start))
        second_start = int(second.get("start_frame", 0))
        second_end = int(second.get("end_frame", second_start))
        intersection = max(0, min(first_end, second_end) - max(first_start, second_start) + 1)
        union = max(first_end, second_end) - min(first_start, second_start) + 1
        return float(intersection / union) if union > 0 else 0.0

    @staticmethod
    def _majority_label(labels: List[object]) -> str:
        counts: Dict[str, int] = {}
        for label in labels:
            name = str(label)
            counts[name] = counts.get(name, 0) + 1
        if not counts:
            return "unknown"
        return sorted(counts.items(), key=lambda item: item[1], reverse=True)[0][0]

    @torch.no_grad()
    def prepare_training_inputs(self, frame_dir: str) -> Dict[str, object]:
        """Cache all frozen image, text, optical-flow and trajectory preprocessing."""
        dataset = FrameDataset(frame_dir)
        frame_signature = (
            sum(path.stat().st_size for path in dataset.image_paths),
            max(path.stat().st_mtime_ns for path in dataset.image_paths),
        )
        cache_key = {
            "cache_version": 14,
            "motion_proposal_policy": "frozen_context_residual_v1",
            "frame_dir": str(frame_dir),
            "num_frames": len(dataset),
            "frame_signature": frame_signature,
            "clip_model": self.clip_model,
            "pyramid_layers": str(self.image_encoder.pyramid_layers),
            "top_k": self.top_k,
            "local_attention_mode": self.local_attention_mode,
            "local_attention_local_text_weight": self.local_attention_local_text_weight,
            "local_attention_context_residual_weight": self.local_attention_context_residual_weight,
            "local_attention_temperature": self.local_attention_temperature,
            "local_attention_class_prior_temperature": self.local_attention_class_prior_temperature,
            "local_attention_dim": self.local_attention_dim,
            "local_attention_learned_weight": self.local_attention_learned_weight,
            "local_match_max_weight": self.local_match_max_weight,
            "patch_tracker_one_to_one": self.patch_tracker_one_to_one,
            "multiscale_fusion_mode": self.multiscale_fusion_mode,
            "multiscale_residual_max_weight": self.multiscale_residual_max_weight,
            "multiscale_residual_init_weight": self.multiscale_residual_init_weight,
            "flow_backend": self.flow_backend,
            "flow_use_local_regions": self.flow_use_local_regions,
            "flow_local_radius_ratio": self.flow_local_radius_ratio,
            "flow_compensate_global_motion": self.flow_compensate_global_motion,
            "flow_use_motion_regions": self.flow_use_motion_regions,
            "flow_motion_region_top_k": self.flow_motion_region_top_k,
            "flow_motion_saliency_percentile": self.flow_motion_saliency_percentile,
            "flow_motion_saliency_min_score": self.flow_motion_saliency_min_score,
            "flow_motion_region_mode": self.flow_motion_region_mode,
            "prompts": str(self.prompts),
            "ablations": str(self.ablations),
        }
        if self.flow_use_tracking_prior:
            cache_key.update(
                {
                    "flow_use_tracking_prior": True,
                    "patch_tracker_flow_prior_weight": self.patch_tracker_flow_prior_weight,
                }
            )

        def compute():
            images = [dataset[index]["image"] for index in range(len(dataset))]
            features = self.encode_video(
                images,
                cache_key={"frame_dir": str(frame_dir), "num_frames": len(images)},
            )
            flipped_images = [
                image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                for image in images
            ]
            flipped_features = self.encode_video(
                flipped_images,
                cache_key={
                    "frame_dir": str(frame_dir),
                    "num_frames": len(images),
                    "horizontal_flip": True,
                },
            )
            text_outputs = self._get_text_outputs()
            global_features = features["global_features"].to(self.runtime_device)
            clip_class_scores = self._compute_clip_class_scores(global_features, text_outputs)
            selected_patch_features = self._select_local_patch_features(
                features,
                global_features=global_features,
            )
            topk_indices, topk_positions = self.local_attention.motion_proposals(
                selected_patch_features,
                global_features,
                self.top_k,
                features["patch_grid_size"],
            )

            use_optical_flow = bool(self.ablations["use_optical_flow"])
            use_behavior = bool(self.ablations["use_behavior"])
            use_tracking_prior = bool(
                self.flow_use_tracking_prior and use_behavior
            )
            if use_optical_flow or use_tracking_prior:
                flow_outputs = self.flow_encoder.encode_segment(
                    images,
                    topk_positions=topk_positions.detach().cpu(),
                )
                flow_attributes = flow_outputs["flow_attributes"].float().cpu()
                flow_frame_attributes = flow_outputs["frame_aligned_flow_features"].float().cpu()
                motion_confidence = float(flow_outputs["motion_confidence"])
            else:
                flow_attributes = torch.zeros(1, 8)
                flow_frame_attributes = torch.zeros(global_features.shape[0], 8)
                motion_confidence = 0.0
                flow_outputs = {
                    "patch_displacements": torch.zeros(
                        max(global_features.shape[0] - 1, 0),
                        topk_indices.shape[1],
                        2,
                    )
                }

            if use_behavior:
                track_outputs = self.patch_tracker(
                    selected_patch_features.detach().cpu(),
                    topk_indices.detach().cpu(),
                    topk_positions.detach().cpu(),
                    flow_displacements=(
                        flow_outputs["patch_displacements"]
                        if use_tracking_prior
                        else None
                    ),
                )
                behavior_frame_attributes = self.behavior_encoder.frame_attributes(
                    track_outputs["track_positions"].to(self.runtime_device)
                )
                behavior_frame_attributes = behavior_frame_attributes.float().cpu()
            else:
                behavior_frame_attributes = torch.zeros(
                    global_features.shape[0],
                    self.behavior_encoder.feature_dim,
                )

            return {
                "global_features": global_features.float().cpu(),
                "patch_features": features["patch_features"].float().cpu(),
                "pyramid_patch_features": {
                    name: values.float().cpu()
                    for name, values in features.get("pyramid_patch_features", {}).items()
                },
                "flipped_global_features": flipped_features["global_features"].float().cpu(),
                "flipped_patch_features": flipped_features["patch_features"].float().cpu(),
                "flipped_pyramid_patch_features": {
                    name: values.float().cpu()
                    for name, values in flipped_features.get(
                        "pyramid_patch_features", {}
                    ).items()
                },
                "patch_grid_size": tuple(features["patch_grid_size"]),
                "clip_class_scores": clip_class_scores.float().cpu(),
                "flow_attributes": flow_attributes,
                "flow_frame_attributes": flow_frame_attributes,
                "flow_patch_displacements": flow_outputs["patch_displacements"],
                "behavior_frame_attributes": behavior_frame_attributes,
                "motion_confidence": motion_confidence,
            }

        return self.training_input_cache.get_or_compute(cache_key, compute)

    def _build_fused_from_cached_inputs(
        self,
        cached_inputs: Dict[str, object],
        compute_attention_equivariance: bool = True,
    ):
        raw_global_features = cached_inputs["global_features"].to(self.runtime_device)
        global_features = self._adapt_global_features(raw_global_features)
        cached_clip_scores = cached_inputs.get("clip_class_scores")
        frozen_clip_class_scores = (
            cached_clip_scores.to(self.runtime_device)
            if cached_clip_scores is not None
            else torch.zeros(global_features.shape[0], len(self.class_names) - 1, device=self.runtime_device)
        )
        text_outputs = self._get_text_outputs()
        clip_class_scores = self._compute_clip_class_scores(global_features, text_outputs)
        reference_clip_class_scores = self._compute_clip_class_scores(
            global_features,
            text_outputs,
            use_text_lora=False,
        )
        normal_clip_similarity = self._compute_normal_clip_similarity(
            global_features, text_outputs
        )
        patch_features = self._select_local_patch_features(
            cached_inputs,
            global_features=global_features,
        )
        attention_outputs = self.local_attention(patch_features, global_features)
        attention_equivariance_loss = global_features.new_zeros(())
        if compute_attention_equivariance:
            flipped_global_features = self._adapt_global_features(
                cached_inputs["flipped_global_features"].to(self.runtime_device)
            )
            flipped_patch_features = self._select_local_patch_features(
                {
                    "patch_features": cached_inputs["flipped_patch_features"],
                    "pyramid_patch_features": cached_inputs.get(
                        "flipped_pyramid_patch_features", {}
                    ),
                },
                global_features=flipped_global_features,
            )
            flipped_attention_outputs = self.local_attention(
                flipped_patch_features,
                flipped_global_features,
            )
            grid_h, grid_w = cached_inputs["patch_grid_size"]
            original_attention_map = attention_outputs["attention_weights"].reshape(
                -1, int(grid_h), int(grid_w)
            )
            flipped_attention_map = flipped_attention_outputs["attention_weights"].reshape(
                -1, int(grid_h), int(grid_w)
            ).flip(dims=[2])
            attention_equivariance_loss = F.smooth_l1_loss(
                original_attention_map,
                flipped_attention_map,
            )
        attention_position_distribution = attention_outputs["attention_weights"].mean(dim=0)
        if self.ablations["use_local_text"]:
            local_class_scores = self._compute_local_text_class_scores(
                patch_features,
                attention_outputs["enhanced_patch_features"],
                attention_outputs["topk_indices"],
                attention_outputs["topk_weights"],
                text_outputs["local_text_features"],
            )
            local_match_score = local_class_scores.max(dim=-1).values
        else:
            local_match_score = torch.zeros(global_features.shape[0], device=self.runtime_device)
            local_class_scores = torch.zeros(
                global_features.shape[0],
                len(self.class_names) - 1,
                device=self.runtime_device,
            )
        time_steps = global_features.shape[0]

        if self.ablations["use_optical_flow"]:
            flow_frame_attributes = cached_inputs["flow_frame_attributes"].to(self.runtime_device)
            flow_embedding = self.motion_feature_scale * self.flow_encoder.projection(flow_frame_attributes)
        else:
            flow_embedding = torch.zeros(time_steps, 128, device=self.runtime_device)

        if self.ablations["use_behavior"]:
            behavior_outputs = self.behavior_encoder.encode_frame_attributes(
                cached_inputs["behavior_frame_attributes"].to(self.runtime_device)
            )
            behavior_embedding = self.behavior_feature_scale * behavior_outputs["frame_behavior_embeddings"]
            behavior_logits = behavior_outputs["behavior_logits"]
            frame_behavior_logits = behavior_outputs["frame_behavior_logits"]
            dynamic_class_logits = self.motion_event_classifier(
                behavior_outputs["dynamic_attributes"]
            )
        else:
            behavior_embedding = torch.zeros(time_steps, 128, device=self.runtime_device)
            behavior_logits = torch.zeros(
                1,
                len(self.behavior_encoder.behavior_types),
                device=self.runtime_device,
            )
            frame_behavior_logits = torch.zeros(
                time_steps,
                len(self.behavior_encoder.behavior_types),
                device=self.runtime_device,
            )
            dynamic_class_logits = torch.zeros(
                time_steps,
                len(self.class_names) - 1,
                device=self.runtime_device,
            )

        fused_features = torch.cat(
            [global_features, local_match_score.unsqueeze(-1), flow_embedding, behavior_embedding],
            dim=-1,
        )
        auxiliary = {
            "local_match_score": local_match_score,
            "local_class_scores": local_class_scores,
            "attention_equivariance_loss": attention_equivariance_loss,
            "attention_position_distribution": attention_position_distribution,
            "clip_class_scores": clip_class_scores,
            "frozen_clip_class_scores": frozen_clip_class_scores,
            "reference_clip_class_scores": reference_clip_class_scores,
            "normal_clip_similarity": normal_clip_similarity,
            "visual_prototype_scores": self._compute_visual_prototype_scores(
                global_features
            ),
            "motion_confidence": torch.tensor(
                float(cached_inputs["motion_confidence"]),
                device=self.runtime_device,
            ),
            "behavior_logits": behavior_logits,
            "frame_behavior_logits": frame_behavior_logits,
            "dynamic_class_logits": dynamic_class_logits,
        }
        return fused_features, auxiliary

    @torch.no_grad()
    def _get_text_outputs(self):
        if self._text_outputs_cache is None:
            self._text_outputs_cache = self.text_encoder.encode_all()
            frame_normal_prompts = getattr(self, "frame_normal_prompts", ())
            if frame_normal_prompts:
                self._text_outputs_cache["frame_normal_text_features"] = (
                    self.text_encoder._encode_text_list(list(frame_normal_prompts))
                )
        return self._text_outputs_cache

    def _compute_normal_clip_similarity(self, global_features, text_outputs):
        normal_features = text_outputs.get("frame_normal_text_features")
        if normal_features is None:
            normal_features = text_outputs["global_text_features"][0:1]
        similarities = F.normalize(global_features.float(), dim=-1) @ F.normalize(
            normal_features.to(global_features.device).float(), dim=-1
        ).T
        return similarities.max(dim=-1).values

    def _build_fused_sequence(self, images: List, features: Dict[str, object], text_outputs: Dict[str, object]):
        global_features = self._adapt_global_features(features["global_features"].to(self.runtime_device))
        clip_class_scores = self._compute_clip_class_scores(global_features, text_outputs)
        reference_clip_class_scores = self._compute_clip_class_scores(
            global_features,
            text_outputs,
            use_text_lora=False,
        )
        normal_clip_similarity = self._compute_normal_clip_similarity(
            global_features, text_outputs
        )
        patch_features = self._select_local_patch_features(
            features,
            global_features=global_features,
        )
        patch_grid_size = features["patch_grid_size"]
        attention_outputs = self.local_attention(
            patch_features,
            global_features,
        )
        topk_indices = attention_outputs["topk_indices"]
        topk_positions = self.local_attention.indices_to_positions(topk_indices, patch_grid_size).to(self.runtime_device)
        if self.ablations["use_local_text"]:
            local_class_scores = self._compute_local_text_class_scores(
                patch_features,
                attention_outputs["enhanced_patch_features"],
                topk_indices,
                attention_outputs["topk_weights"],
                text_outputs["local_text_features"],
            )
            local_match_score = local_class_scores.max(dim=-1).values
        else:
            local_match_score = torch.zeros(global_features.shape[0], device=self.runtime_device)
            local_class_scores = torch.zeros(
                global_features.shape[0],
                len(self.class_names) - 1,
                device=self.runtime_device,
            )

        use_optical_flow = bool(self.ablations["use_optical_flow"])
        use_behavior = bool(self.ablations["use_behavior"])
        use_tracking_prior = bool(self.flow_use_tracking_prior and use_behavior)
        if use_optical_flow or use_behavior:
            motion_indices, motion_positions = self.local_attention.motion_proposals(
                patch_features,
                features["global_features"].to(self.runtime_device),
                self.top_k,
                patch_grid_size,
            )
        else:
            motion_indices, motion_positions = topk_indices, topk_positions

        if use_optical_flow or use_tracking_prior:
            flow_outputs = self.flow_encoder.encode_segment(
                images,
                topk_positions=motion_positions.detach().cpu(),
            )
        else:
            flow_outputs = self.flow_encoder.encode_segment(
                images[:1],
                topk_positions=None,
            )

        if use_optical_flow:
            flow_embedding = self.motion_feature_scale * self.flow_encoder.projection(
                flow_outputs["frame_aligned_flow_features"].to(self.runtime_device)
            )
            motion_confidence = torch.tensor(float(flow_outputs["motion_confidence"]), device=self.runtime_device)
        else:
            flow_embedding = torch.zeros(global_features.shape[0], 128, device=self.runtime_device)
            motion_confidence = torch.tensor(0.0, device=self.runtime_device)

        if use_behavior:
            track_outputs = self.patch_tracker(
                patch_features.detach().cpu(),
                motion_indices.detach().cpu(),
                motion_positions.detach().cpu(),
                flow_displacements=(
                    flow_outputs["patch_displacements"]
                    if use_tracking_prior
                    else None
                ),
            )
            behavior_frame_attributes = self.behavior_encoder.frame_attributes(
                track_outputs["track_positions"].to(self.runtime_device)
            )
            behavior_outputs = self.behavior_encoder.encode_frame_attributes(behavior_frame_attributes)
            behavior_embedding = self.behavior_feature_scale * behavior_outputs["frame_behavior_embeddings"]
            behavior_logits = behavior_outputs["behavior_logits"]
            frame_behavior_logits = behavior_outputs["frame_behavior_logits"]
            dynamic_class_logits = self.motion_event_classifier(
                behavior_outputs["dynamic_attributes"]
            )
        else:
            behavior_embedding = torch.zeros(global_features.shape[0], 128, device=self.runtime_device)
            behavior_logits = torch.zeros(1, len(self.behavior_encoder.behavior_types), device=self.runtime_device)
            frame_behavior_logits = torch.zeros(
                global_features.shape[0],
                len(self.behavior_encoder.behavior_types),
                device=self.runtime_device,
            )
            dynamic_class_logits = torch.zeros(
                global_features.shape[0],
                len(self.class_names) - 1,
                device=self.runtime_device,
            )
        fused_features = torch.cat([global_features, local_match_score.unsqueeze(-1), flow_embedding, behavior_embedding], dim=-1)
        auxiliary = {
            "local_match_score": local_match_score,
            "local_class_scores": local_class_scores,
            "clip_class_scores": clip_class_scores,
            "reference_clip_class_scores": reference_clip_class_scores,
            "normal_clip_similarity": normal_clip_similarity,
            "visual_prototype_scores": self._compute_visual_prototype_scores(
                global_features
            ),
            "motion_confidence": motion_confidence,
            "behavior_logits": behavior_logits,
            "frame_behavior_logits": frame_behavior_logits,
            "dynamic_class_logits": dynamic_class_logits,
            "topk_positions": topk_positions,
            "flow_outputs": flow_outputs,
        }
        return fused_features, auxiliary

    def refine_candidate_segments(
        self,
        images: List,
        result_df: pd.DataFrame,
        segment_df: pd.DataFrame,
        features: Dict[str, object],
        text_outputs: Dict[str, object],
    ) -> pd.DataFrame:
        """Refine candidate segments with local text, flow, patch tracks and temporal modeling."""
        columns = [
            "segment_id", "start_frame", "end_frame", "event_class", "event_class_scores", "event_score",
            "motion_type", "motion_confidence", "mean_motion", "still_ratio",
            "local_patch_motion", "behavior_type", "top_patch_positions",
        ]
        if segment_df.empty:
            return pd.DataFrame(columns=columns)

        rows: List[Dict] = []
        global_features = features["global_features"]
        patch_features = self._select_local_patch_features(
            features,
            global_features=global_features.to(self.runtime_device),
        )
        patch_grid_size = features["patch_grid_size"]

        for _, segment in segment_df.iterrows():
            start = int(segment["start_frame"])
            end = int(segment["end_frame"])
            segment_slice = slice(start, end + 1)
            seg_images = images[start : end + 1]
            seg_features = {
                "global_features": global_features[segment_slice],
                "patch_features": patch_features[segment_slice],
                "patch_grid_size": patch_grid_size,
            }
            fused_features, auxiliary = self._build_fused_sequence(seg_images, seg_features, text_outputs)
            temporal_outputs, anomaly_logits, class_logits = self._classify_sequence(fused_features.float())
            text_alignment_logits = self._compute_text_alignment_logits(
                temporal_outputs["frame_level_temporal_features"],
            )
            event_class_logits = self._compute_event_class_logits(
                temporal_outputs["frame_level_temporal_features"],
            )
            fused_class_logits = self._fuse_class_logits(
                class_logits,
                text_alignment_logits,
                auxiliary,
                event_class_logits=event_class_logits,
            )
            segment_frame_scores = self._compute_frame_scores(
                anomaly_logits,
                fused_class_logits,
                text_alignment_logits=text_alignment_logits,
                auxiliary=auxiliary,
            )
            segment_class_logits = self._aggregate_segment_class_logits(
                fused_class_logits,
                frame_scores=segment_frame_scores,
                event_class_logits=event_class_logits,
                text_alignment_logits=text_alignment_logits,
                auxiliary=auxiliary,
            )
            class_probs = torch.sigmoid(segment_class_logits)
            event_class = self._format_multilabel_prediction(class_probs)
            learned_score = float(torch.sigmoid(anomaly_logits.max()).item())
            temporal_score = float(temporal_outputs["event_score"].item())
            flow_outputs = auxiliary["flow_outputs"]
            event_score_column = (
                "segment_score"
                if self.segment_score_source in {"pre_sharpened", "smoothed", "boundary"}
                and "segment_score" in result_df.columns
                else "anomaly_score"
            )
            event_score = self._combine_event_score(
                result_df.loc[segment_slice, event_score_column],
                learned_score,
                temporal_score,
                flow_outputs,
            )
            positions_text = self._format_positions(auxiliary["topk_positions"].detach().cpu())
            attributes = flow_outputs["flow_attributes"].squeeze(0)
            behavior_type = self._behavior_type(auxiliary["behavior_logits"])

            row = {
                "segment_id": int(segment["segment_id"]),
                "start_frame": start,
                "end_frame": end,
                "event_class": event_class,
                "event_class_scores": self._format_class_score_text(class_probs),
                "event_score": event_score,
                "motion_type": flow_outputs["motion_type"],
                "motion_confidence": float(flow_outputs["motion_confidence"]),
                "mean_motion": float(attributes[0].item()),
                "still_ratio": float(attributes[6].item()),
                "local_patch_motion": float(attributes[7].item()),
                "behavior_type": behavior_type,
                "top_patch_positions": positions_text,
            }
            rows.append(row)

            result_df.loc[segment_slice, "top_patch_positions"] = positions_text
            result_df.loc[segment_slice, "motion_type"] = row["motion_type"]
            result_df.loc[segment_slice, "behavior_type"] = behavior_type
            result_df.loc[segment_slice, "event_score"] = event_score
            result_df.loc[segment_slice, "mean_motion"] = row["mean_motion"]
            result_df.loc[segment_slice, "still_ratio"] = row["still_ratio"]

        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def _format_positions(topk_positions: torch.Tensor) -> str:
        if topk_positions.numel() == 0:
            return ""
        first_frame_positions = topk_positions[0].tolist()
        return ";".join([f"({x:.3f},{y:.3f})" for x, y in first_frame_positions])

    def _classify_sequence(
        self,
        fused_features: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ):
        if self.ablations["use_temporal"]:
            temporal_outputs = self.temporal_transformer(
                fused_features,
                padding_mask=padding_mask,
            )
            temporal_features = temporal_outputs["frame_level_temporal_features"]
            anomaly_logits = self.anomaly_classifier(temporal_features).squeeze(-1)
            class_logits = self.classifier(temporal_features)
            if padding_mask is not None:
                anomaly_logits = anomaly_logits.masked_fill(padding_mask, -20.0)
            return temporal_outputs, anomaly_logits, class_logits
        # Keep the shared dimensional projection in the no-temporal ablation so
        # downstream heads receive the same 512-D representation as the full
        # model. Only positional encoding, event-token aggregation and the
        # Transformer encoder are removed by this variant.
        frame_features = self.temporal_transformer.input_projection(fused_features)
        anomaly_logits = self.anomaly_classifier(frame_features).squeeze(-1)
        class_logits = self.classifier(frame_features)
        frame_scores = torch.sigmoid(anomaly_logits)
        if frame_features.dim() == 3:
            if padding_mask is None:
                event_embedding = frame_features.mean(dim=1)
            else:
                valid = (~padding_mask).unsqueeze(-1).to(frame_features.dtype)
                event_embedding = (frame_features * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
                frame_scores = frame_scores.masked_fill(padding_mask, 0.0)
                anomaly_logits = anomaly_logits.masked_fill(padding_mask, -20.0)
            event_score = frame_scores.max(dim=1).values.unsqueeze(-1)
        else:
            event_embedding = frame_features.mean(dim=0, keepdim=True)
            event_score = frame_scores.max().view(1, 1)
        temporal_outputs = {
            "event_embedding": event_embedding,
            "frame_level_temporal_features": frame_features,
            "event_score": event_score,
        }
        return temporal_outputs, anomaly_logits, class_logits

    def _compute_frame_scores(
        self,
        anomaly_logits: torch.Tensor,
        class_logits: torch.Tensor,
        text_alignment_logits: Optional[torch.Tensor] = None,
        auxiliary: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        anomaly_logits = anomaly_logits.float()
        if class_logits.numel() == 0:
            return torch.sigmoid(anomaly_logits)
        class_signal = class_logits.float().max(dim=-1).values
        text_signal = (
            text_alignment_logits.float().max(dim=-1).values
            if text_alignment_logits is not None and text_alignment_logits.numel() > 0
            else torch.zeros_like(anomaly_logits)
        )
        local_signal = (
            auxiliary["local_match_score"].to(anomaly_logits.device).float()
            if auxiliary and "local_match_score" in auxiliary
            else torch.zeros_like(anomaly_logits)
        )
        clip_signal = (
            auxiliary["clip_class_scores"].to(anomaly_logits.device).float().max(dim=-1).values
            if auxiliary and "clip_class_scores" in auxiliary
            else torch.zeros_like(anomaly_logits)
        )
        frozen_clip_signal = (
            auxiliary["frozen_clip_class_scores"].to(anomaly_logits.device).float().max(dim=-1).values
            if auxiliary and "frozen_clip_class_scores" in auxiliary
            else clip_signal
        )
        reference_clip_signal = (
            auxiliary["reference_clip_class_scores"].to(anomaly_logits.device).float().max(dim=-1).values
            if auxiliary and "reference_clip_class_scores" in auxiliary
            else clip_signal
        )
        clip_prior_scores = torch.sigmoid(clip_signal)
        frozen_clip_prior_scores = torch.sigmoid(frozen_clip_signal)
        reference_clip_prior_scores = torch.sigmoid(reference_clip_signal)
        normal_clip_signal = (
            auxiliary["normal_clip_similarity"].to(anomaly_logits.device).float()
            if auxiliary and "normal_clip_similarity" in auxiliary
            else torch.zeros_like(reference_clip_signal)
        )
        contrastive_clip_prior_scores = torch.sigmoid(
            8.0 * (reference_clip_signal - normal_clip_signal)
        )
        signals = torch.stack(
            [
                anomaly_logits,
                self._standardize_vector_signal(class_signal),
                self._standardize_vector_signal(text_signal),
                self._standardize_vector_signal(local_signal),
                self._standardize_vector_signal(clip_signal),
            ],
            dim=-1,
        )
        anomaly_scores = torch.sigmoid(anomaly_logits)
        fused_scores = torch.sigmoid(self.frame_score_fusion(signals).squeeze(-1))
        fused_scores = (
            (1.0 - self.frame_score_fusion_alpha) * anomaly_scores
            + self.frame_score_fusion_alpha * fused_scores
        )
        if self.frame_score_source in {"clip", "clip_prior", "global_clip"}:
            fused_scores = clip_prior_scores
        elif self.frame_score_source in {"frozen_clip", "frozen_clip_prior", "raw_clip_prior"}:
            fused_scores = frozen_clip_prior_scores
        elif self.frame_score_source in {"reference_clip", "reference_clip_prior", "clip_reference_prior"}:
            fused_scores = reference_clip_prior_scores
        elif self.frame_score_source in {
            "reference_residual",
            "clip_anchored_residual",
            "anchored_residual",
        }:
            residual = torch.tanh(
                self.frame_residual_calibrator(signals).squeeze(-1)
            )
            fused_scores = torch.sigmoid(
                reference_clip_signal + self.frame_residual_scale * residual
            )
        elif self.frame_score_source in {
            "learned_residual",
            "learned_anchored_residual",
        }:
            if self.frame_clip_prior_weight > 0:
                weight = self.frame_clip_prior_weight
                if self.frame_clip_prior_source in {"reference", "reference_clip", "reference_clip_prior"}:
                    prior_scores = reference_clip_prior_scores
                elif self.frame_clip_prior_source == "reference_contrastive":
                    prior_scores = contrastive_clip_prior_scores
                elif self.frame_clip_prior_source in {"frozen", "frozen_clip", "raw_clip"}:
                    prior_scores = frozen_clip_prior_scores
                else:
                    prior_scores = clip_prior_scores
                fused_scores = (1.0 - weight) * fused_scores + weight * prior_scores
            residual = torch.tanh(
                self.frame_residual_calibrator(signals).squeeze(-1)
            )
            base_logit = torch.logit(fused_scores.clamp(1e-5, 1.0 - 1e-5))
            fused_scores = torch.sigmoid(
                base_logit + self.frame_residual_scale * residual
            )
        elif self.frame_clip_prior_weight > 0:
            weight = self.frame_clip_prior_weight
            if self.frame_clip_prior_source in {"reference", "reference_clip", "reference_clip_prior"}:
                prior_scores = reference_clip_prior_scores
            elif self.frame_clip_prior_source == "reference_contrastive":
                prior_scores = contrastive_clip_prior_scores
            elif self.frame_clip_prior_source in {"frozen", "frozen_clip", "raw_clip"}:
                prior_scores = frozen_clip_prior_scores
            else:
                prior_scores = clip_prior_scores
            fused_scores = (1.0 - weight) * fused_scores + weight * prior_scores
        if self.class_gate_weight <= 0:
            return fused_scores
        class_confidence = torch.sigmoid(class_logits.float()).max(dim=-1).values
        gate_confidence = class_confidence.detach() if self.training else class_confidence
        gate = (1.0 - self.class_gate_weight) + self.class_gate_weight * gate_confidence
        return fused_scores * gate

    @staticmethod
    def _standardize_vector_signal(values: torch.Tensor) -> torch.Tensor:
        values = values.float()
        if values.numel() <= 1:
            return values
        return (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-4)

    def _compute_text_alignment_logits(self, frame_features: torch.Tensor) -> torch.Tensor:
        if frame_features.shape[-1] == 512:
            projected = self.text_projection(frame_features)
        else:
            projected = self.frame_text_projection(frame_features)
        projected = F.normalize(projected, dim=-1)
        text_features = self._adapted_abnormal_text_features(self._get_text_outputs())
        return projected @ text_features.T / self.text_alignment_temperature

    def _compute_event_class_logits(self, frame_features: torch.Tensor) -> torch.Tensor:
        """Class-specific temporal evidence pooling for event-level recognition."""
        if frame_features.dim() == 3:
            return torch.stack(
                [self._compute_event_class_logits(sequence) for sequence in frame_features],
                dim=0,
            )
        normalized_frames = F.normalize(self.event_class_norm(frame_features.float()), dim=-1)
        queries = F.normalize(self.event_class_queries, dim=-1)
        attention_logits = normalized_frames @ queries.T / self.event_class_temperature
        attention = torch.softmax(attention_logits.transpose(0, 1), dim=-1)
        pooled = attention @ normalized_frames
        logits = (pooled * queries).sum(dim=-1) / self.event_class_temperature
        return logits + self.event_class_bias

    def _compute_clip_class_scores(
        self,
        global_features: torch.Tensor,
        text_outputs: Dict[str, object],
        use_text_lora: bool = True,
    ) -> torch.Tensor:
        image_features = F.normalize(global_features.to(self.runtime_device).float(), dim=-1)
        text_features = self._adapted_abnormal_text_features(text_outputs, use_lora=use_text_lora)
        return image_features @ text_features.T

    @staticmethod
    def _clip_prior_from_class_scores(clip_class_scores: torch.Tensor) -> torch.Tensor:
        if not isinstance(clip_class_scores, torch.Tensor) or clip_class_scores.numel() == 0:
            return torch.empty(0)
        if clip_class_scores.dim() == 1:
            return torch.sigmoid(clip_class_scores)
        return torch.sigmoid(clip_class_scores.max(dim=-1).values)

    def _adapt_global_features(self, global_features: torch.Tensor) -> torch.Tensor:
        global_features = F.normalize(global_features.float(), dim=-1)
        if not self.use_domain_adapter:
            adapted = global_features
        else:
            adapted = self.domain_adapter(global_features)
        if self.use_clip_lora_adapter:
            adapted = self.visual_clip_lora_adapter(adapted)
        return adapted

    def _adapted_abnormal_text_features(self, text_outputs: Dict[str, object], use_lora: bool = True) -> torch.Tensor:
        text_features = text_outputs["global_text_features"][1:].to(self.runtime_device).float()
        text_features = F.normalize(text_features, dim=-1)
        if use_lora and self.use_text_lora_adapter:
            text_features = self.text_clip_lora_adapter(text_features)
        if not self.use_text_prototype_adapter or self.text_prototype_scale <= 0:
            return text_features
        return F.normalize(text_features + self.text_prototype_scale * self.text_prototype_delta, dim=-1)

    def _fuse_class_logits(
        self,
        class_logits: torch.Tensor,
        text_alignment_logits: Optional[torch.Tensor] = None,
        auxiliary: Optional[Dict[str, torch.Tensor]] = None,
        event_class_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fused = class_logits.float()
        if self.class_text_fusion_weight > 0 and text_alignment_logits is not None:
            fused = fused + self.class_text_fusion_weight * self._standardize_class_signal(
                text_alignment_logits.float()
            )
        if auxiliary and self.clip_class_fusion_weight > 0 and "clip_class_scores" in auxiliary:
            fused = fused + self.clip_class_fusion_weight * self._standardize_class_signal(
                auxiliary["clip_class_scores"].to(fused.device).float()
            )
        if auxiliary and self.local_class_fusion_weight > 0 and "local_class_scores" in auxiliary:
            fused = fused + self.local_class_fusion_weight * self._standardize_class_signal(
                auxiliary["local_class_scores"].to(fused.device).float()
            )
        if auxiliary and self.behavior_class_fusion_weight > 0 and "frame_behavior_logits" in auxiliary:
            behavior_prior = self._behavior_class_prior_logits(
                auxiliary["frame_behavior_logits"].to(fused.device).float(),
                target_length=fused.shape[0],
            )
            fused = fused + self.behavior_class_fusion_weight * self._standardize_class_signal(behavior_prior)
        if auxiliary and self.dynamic_class_fusion_weight > 0 and "dynamic_class_logits" in auxiliary:
            fused = fused + self.dynamic_class_fusion_weight * self._standardize_class_signal(
                auxiliary["dynamic_class_logits"].to(fused.device).float()
            )
        if self.event_class_fusion_weight > 0 and event_class_logits is not None:
            event_signal = event_class_logits.to(fused.device).float()
            if fused.dim() == 2 and event_signal.dim() == 1:
                event_signal = event_signal.unsqueeze(0).expand(fused.shape[0], -1)
            fused = fused + self.event_class_fusion_weight * self._standardize_class_signal(event_signal)
        if self.class_logit_adjustment_strength > 0:
            fused = fused + self.class_logit_prior_bias.to(fused.device, dtype=fused.dtype)
        return fused

    @staticmethod
    def _standardize_class_signal(logits: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0 or logits.shape[-1] <= 1:
            return logits
        mean = logits.mean(dim=-1, keepdim=True)
        std = logits.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4)
        return (logits - mean) / std

    def _behavior_class_prior_logits(self, behavior_logits: torch.Tensor, target_length: int) -> torch.Tensor:
        if behavior_logits.dim() == 1:
            behavior_logits = behavior_logits.unsqueeze(0)
        if behavior_logits.shape[0] == 1 and target_length > 1:
            behavior_logits = behavior_logits.expand(target_length, -1)
        if behavior_logits.shape[0] != target_length:
            behavior_logits = behavior_logits[:target_length]
        mapping = behavior_logits.new_zeros(
            len(self.behavior_encoder.behavior_types),
            len(self.class_names) - 1,
        )

        def add(behavior_name: str, class_name: str, weight: float):
            if behavior_name not in self.behavior_encoder.behavior_types or class_name not in self.class_names:
                return
            behavior_index = self.behavior_encoder.behavior_types.index(behavior_name)
            class_index = self.class_names.index(class_name) - 1
            if class_index >= 0:
                mapping[behavior_index, class_index] = float(weight)

        add("stopped", "stopped_vehicle", 1.0)
        add("stopped", "congestion", 0.45)
        add("wrong_direction", "wrong_way", 1.0)
        add("wrong_direction", "vehicle_uturn", 0.65)
        add("pedestrian_motion", "pedestrian_walk", 1.0)
        add("pedestrian_motion", "non_motor_vehicle", 0.35)
        add("lateral_intrusion", "vehicle_uturn", 0.55)
        add("lateral_intrusion", "pedestrian_walk", 0.35)
        add("lateral_intrusion", "non_motor_vehicle", 0.35)
        add("lateral_intrusion", "road_obstacle", 0.25)
        add("unstable_motion", "vehicle_collision", 0.85)
        add("unstable_motion", "object_collision", 0.75)
        add("unstable_motion", "rollover", 0.65)
        return torch.softmax(behavior_logits, dim=-1) @ mapping

    def _select_local_patch_features(
        self,
        features: Dict[str, object],
        global_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        high_features = features["patch_features"]
        target_device = (
            global_features.device
            if isinstance(global_features, torch.Tensor)
            else high_features.device
        )
        high_features = high_features.to(target_device)
        if not self.ablations["use_multiscale"]:
            return high_features

        pyramid = features.get("pyramid_patch_features")
        if not isinstance(pyramid, dict):
            return high_features

        if self.multiscale_fusion_mode == "adaptive_high":
            high_features = pyramid.get("high", high_features).to(target_device)
            context = global_features
            if not isinstance(context, torch.Tensor):
                context = high_features.mean(dim=1)
            context = F.normalize(context.to(target_device).float(), dim=-1)
            residual_weights = self.multiscale_residual_max_weight * torch.sigmoid(
                self.scale_fusion_gate(context)
            )
            fused = high_features.float()
            for index, name in enumerate(("low", "mid")):
                scale_features = pyramid.get(name)
                if isinstance(scale_features, torch.Tensor):
                    fused = fused + residual_weights[:, index, None, None] * scale_features.to(
                        target_device
                    ).float()
            return F.normalize(fused, dim=-1)

        selected = [
            pyramid[name].to(target_device)
            for name in ("low", "mid")
            if name in pyramid
        ]
        if selected:
            return F.normalize(torch.stack(selected, dim=0).mean(dim=0), dim=-1)
        return high_features

    def _compute_best_local_text_matching(
        self,
        patch_features,
        enhanced_patch_features,
        topk_indices,
        topk_weights,
        local_text_features,
    ):
        class_scores = self._compute_local_text_class_scores(
            patch_features,
            enhanced_patch_features,
            topk_indices,
            topk_weights,
            local_text_features,
        )
        if class_scores.numel() == 0:
            return torch.zeros(patch_features.shape[0], device=self.runtime_device)
        return class_scores.max(dim=-1).values

    def _compute_local_text_class_scores(
        self,
        patch_features,
        enhanced_patch_features,
        topk_indices,
        topk_weights,
        local_text_features,
    ):
        class_scores = []
        for class_name in self.class_names[1:]:
            if class_name not in local_text_features:
                class_scores.append(torch.zeros(patch_features.shape[0], device=self.runtime_device))
                continue
            class_scores.append(
                self._compute_local_text_matching(
                    patch_features,
                    enhanced_patch_features,
                    topk_indices,
                    topk_weights,
                    class_name,
                    local_text_features,
                )
            )
        if not class_scores:
            return torch.zeros(
                patch_features.shape[0],
                len(self.class_names) - 1,
                device=self.runtime_device,
            )
        return torch.stack(class_scores, dim=-1)

    def _compute_local_text_matching(
        self,
        patch_features,
        enhanced_patch_features,
        topk_indices,
        topk_weights,
        pred_class,
        local_text_features,
    ):
        if pred_class not in local_text_features:
            return torch.zeros(patch_features.shape[0], device=self.runtime_device)
        text_features = F.normalize(local_text_features[pred_class].to(self.runtime_device), dim=-1)
        frame_scores = []
        for t in range(patch_features.shape[0]):
            normalized_patches = F.normalize(patch_features[t], dim=-1)
            selected = normalized_patches[topk_indices[t]]
            raw_similarity = selected @ text_features.T
            max_response = raw_similarity.max()

            selected_enhanced = enhanced_patch_features[t, topk_indices[t]]
            weighted_similarity = selected_enhanced @ text_features.T
            selected_weights = topk_weights[t].clamp_min(1e-8)
            patch_response = weighted_similarity.max(dim=-1).values
            weighted_mean = patch_response.sum() / selected_weights.sum()
            topk_score = (
                self.local_match_max_weight * max_response
                + (1.0 - self.local_match_max_weight) * weighted_mean
            )

            # Retain a soft path over every patch so a true anomaly is not
            # discarded solely because it falls outside the hard Top-K set.
            all_similarity = normalized_patches @ text_features.T
            all_patch_response = all_similarity.max(dim=-1).values
            all_attention = enhanced_patch_features[t].norm(dim=-1)
            all_attention = all_attention / all_attention.sum().clamp_min(1e-8)
            soft_score = (all_attention * all_patch_response).sum()
            frame_scores.append(
                self.local_match_topk_path_weight * topk_score
                + (1.0 - self.local_match_topk_path_weight) * soft_score
            )
        return torch.stack(frame_scores)

    def _behavior_type(self, behavior_logits: torch.Tensor) -> str:
        index = int(torch.argmax(behavior_logits.squeeze(0)).item())
        return self.behavior_encoder.behavior_types[index]

    def _aggregate_class_probs(
        self,
        class_logits: torch.Tensor,
        frame_scores: Optional[torch.Tensor] = None,
        event_class_logits: Optional[torch.Tensor] = None,
        topk_ratio: float = 0.2,
    ) -> torch.Tensor:
        if class_logits.dim() == 1:
            logits = class_logits
            if event_class_logits is not None and event_class_logits.shape == logits.shape:
                logits = 0.5 * logits + 0.5 * event_class_logits.to(logits.device)
            return torch.sigmoid(logits)
        if class_logits.numel() == 0:
            return torch.zeros(len(self.class_names) - 1, device=self.runtime_device)
        if frame_scores is None or frame_scores.numel() != class_logits.shape[0]:
            aggregated_logits = class_logits.mean(dim=0)
            if event_class_logits is not None:
                aggregated_logits = self._merge_event_class_logits(aggregated_logits, event_class_logits)
            return torch.sigmoid(aggregated_logits)

        scores = frame_scores.to(class_logits.device).float()
        if scores.numel() == 1:
            return torch.sigmoid(class_logits.squeeze(0))
        k = max(1, int(scores.numel() * max(0.0, min(float(topk_ratio), 1.0))))
        top_indices = torch.topk(scores, k=k).indices
        top_logits = class_logits[top_indices].mean(dim=0)
        classwise_k = max(1, min(k, class_logits.shape[0]))
        classwise_top_logits = torch.topk(class_logits, k=classwise_k, dim=0).values.mean(dim=0)
        weights = torch.softmax(scores, dim=0).unsqueeze(-1)
        weighted_logits = (class_logits * weights).sum(dim=0)
        aggregated_logits = 0.40 * top_logits + 0.35 * classwise_top_logits + 0.25 * weighted_logits
        if event_class_logits is not None:
            aggregated_logits = self._merge_event_class_logits(aggregated_logits, event_class_logits)
        return torch.sigmoid(aggregated_logits)

    def _aggregate_segment_class_logits(
        self,
        class_logits: torch.Tensor,
        frame_scores: Optional[torch.Tensor] = None,
        event_class_logits: Optional[torch.Tensor] = None,
        text_alignment_logits: Optional[torch.Tensor] = None,
        auxiliary: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Fuse class evidence at segment/video level without changing anomaly scores."""
        if class_logits.dim() == 1:
            base_logits = class_logits.float()
            target_length = 1
        else:
            target_length = class_logits.shape[0]
            base_logits = self._pool_class_logits(
                class_logits.float(),
                frame_scores=frame_scores,
                topk_ratio=self.segment_class_topk_ratio,
            )

        weighted_sum = base_logits.new_zeros(base_logits.shape)
        total_weight = 0.0

        def add_signal(signal: Optional[torch.Tensor], weight: float, standardize: bool = True):
            nonlocal weighted_sum, total_weight
            if signal is None or float(weight) <= 0:
                return
            signal = signal.to(base_logits.device, dtype=base_logits.dtype)
            if signal.dim() > 1:
                signal = self._pool_class_logits(
                    signal,
                    frame_scores=frame_scores,
                    topk_ratio=self.segment_class_topk_ratio,
                )
            if signal.shape != base_logits.shape:
                return
            if not bool(torch.count_nonzero(signal).item()):
                return
            if standardize:
                signal = self._standardize_class_signal(signal)
            weighted_sum = weighted_sum + float(weight) * signal
            total_weight += float(weight)

        add_signal(base_logits, self.segment_class_learned_weight)
        add_signal(text_alignment_logits, self.segment_class_text_weight)
        if auxiliary:
            clip_signal = auxiliary.get("reference_clip_class_scores")
            if clip_signal is None:
                clip_signal = auxiliary.get("clip_class_scores")
            add_signal(clip_signal, self.segment_class_clip_weight)
            add_signal(auxiliary.get("local_class_scores"), self.segment_class_local_weight)
            add_signal(
                auxiliary.get("dynamic_class_logits"),
                self.segment_class_dynamic_weight,
            )
            if bool(self.visual_class_prototype_valid.any()):
                add_signal(
                    auxiliary.get("visual_prototype_scores"),
                    self.segment_class_visual_prototype_weight,
                )
            if self.segment_class_behavior_weight > 0 and "frame_behavior_logits" in auxiliary:
                behavior_prior = self._behavior_class_prior_logits(
                    auxiliary["frame_behavior_logits"].to(base_logits.device).float(),
                    target_length,
                )
                add_signal(behavior_prior, self.segment_class_behavior_weight)
        add_signal(event_class_logits, self.segment_class_event_weight)

        fixed_logits = base_logits if total_weight <= 0 else weighted_sum / total_weight
        if self.segment_evidence_calibrator_scale <= 0:
            return fixed_logits

        def pooled_signal(signal: Optional[torch.Tensor]) -> torch.Tensor:
            if signal is None:
                return torch.zeros_like(base_logits)
            signal = signal.to(base_logits.device, dtype=base_logits.dtype)
            if signal.dim() > 1:
                signal = self._pool_class_logits(
                    signal,
                    frame_scores=frame_scores,
                    topk_ratio=self.segment_class_topk_ratio,
                )
            if signal.shape != base_logits.shape:
                return torch.zeros_like(base_logits)
            return self._standardize_class_signal(signal)

        clip_signal = None
        local_signal = None
        visual_prototype_signal = None
        behavior_signal = None
        if auxiliary:
            clip_signal = auxiliary.get("reference_clip_class_scores")
            if clip_signal is None:
                clip_signal = auxiliary.get("clip_class_scores")
            local_signal = auxiliary.get("local_class_scores")
            if bool(self.visual_class_prototype_valid.any()):
                visual_prototype_signal = auxiliary.get("visual_prototype_scores")
            if "frame_behavior_logits" in auxiliary:
                behavior_signal = self._behavior_class_prior_logits(
                    auxiliary["frame_behavior_logits"].to(base_logits.device).float(),
                    target_length,
                )
        evidence = torch.stack(
            [
                pooled_signal(base_logits),
                pooled_signal(text_alignment_logits),
                pooled_signal(clip_signal),
                pooled_signal(local_signal),
                pooled_signal(visual_prototype_signal),
                pooled_signal(event_class_logits),
                pooled_signal(behavior_signal),
            ],
            dim=-1,
        )
        if self.use_classwise_evidence_gate:
            gate = torch.softmax(
                self.segment_evidence_gate_logits.to(evidence.dtype),
                dim=-1,
            )
            fixed_logits = (gate * evidence).sum(dim=-1)
        residual = (
            evidence * self.segment_evidence_weights.to(evidence.dtype)
        ).sum(dim=-1) + self.segment_evidence_bias.to(evidence.dtype)
        output_logits = fixed_logits + self.segment_evidence_calibrator_scale * residual
        if self.use_cross_class_evidence_calibrator:
            cross_class_residual = self.cross_class_evidence_calibrator(
                evidence.reshape(1, -1)
            ).squeeze(0)
            output_logits = (
                output_logits
                + self.cross_class_evidence_calibrator_scale * cross_class_residual
            )
        return output_logits

    def _aggregate_labeled_segment_classes(
        self,
        class_logits: torch.Tensor,
        frame_scores: torch.Tensor,
        text_alignment_logits: torch.Tensor,
        temporal_features: torch.Tensor,
        auxiliary: Dict[str, torch.Tensor],
        labeled_class_segments: Optional[List[Tuple[int, int, int]]],
    ) -> List[Dict[str, torch.Tensor]]:
        if not labeled_class_segments:
            return []
        grouped = {}
        for segment_start, segment_end, label_index in labeled_class_segments:
            label_index = int(label_index)
            if label_index < 0 or label_index >= len(self.class_names) - 1:
                continue
            start = max(0, min(int(segment_start), class_logits.shape[0] - 1))
            end = max(start, min(int(segment_end), class_logits.shape[0] - 1))
            grouped.setdefault((start, end), set()).add(label_index)

        outputs = []
        for (start, end), label_indices in grouped.items():
            segment_slice = slice(start, end + 1)
            segment_auxiliary = {}
            for key in (
                "clip_class_scores",
                "reference_clip_class_scores",
                "local_class_scores",
                "visual_prototype_scores",
                "frame_behavior_logits",
                "dynamic_class_logits",
            ):
                value = auxiliary.get(key)
                if isinstance(value, torch.Tensor) and value.dim() > 1:
                    segment_auxiliary[key] = value[segment_slice]
            segment_event_logits = self._compute_event_class_logits(
                temporal_features[segment_slice]
            )
            logits = self._aggregate_segment_class_logits(
                class_logits[segment_slice],
                frame_scores=frame_scores[segment_slice],
                event_class_logits=segment_event_logits,
                text_alignment_logits=text_alignment_logits[segment_slice],
                auxiliary=segment_auxiliary,
            )
            targets = torch.zeros_like(logits)
            targets[list(sorted(label_indices))] = 1.0
            outputs.append({"logits": logits, "targets": targets})
        return outputs

    def _compute_visual_prototype_scores(
        self,
        global_features: torch.Tensor,
    ) -> torch.Tensor:
        if not bool(self.visual_class_prototype_valid.any()):
            return torch.zeros(
                global_features.shape[0],
                len(self.class_names) - 1,
                device=global_features.device,
                dtype=global_features.dtype,
            )
        features = F.normalize(global_features.float(), dim=-1)
        prototypes = F.normalize(
            self.visual_class_prototypes.to(features.device).float(),
            dim=-1,
        )
        scores = features @ prototypes.T
        invalid = ~self.visual_class_prototype_valid.to(features.device)
        if invalid.any():
            scores[:, invalid] = 0.0
        bank_valid = self.visual_class_prototype_bank_valid.to(features.device)
        if bool(bank_valid.any()):
            bank = F.normalize(
                self.visual_class_prototype_bank.to(features.device).float(),
                dim=-1,
            )
            bank_scores = torch.einsum("td,ckd->tck", features, bank)
            bank_scores = bank_scores.masked_fill(~bank_valid.unsqueeze(0), -1e4)
            bank_scores = bank_scores.max(dim=-1).values
            valid_classes = bank_valid.any(dim=-1)
            bank_scores[:, ~valid_classes] = 0.0
            scores[:, valid_classes] = (
                0.35 * scores[:, valid_classes]
                + 0.65 * bank_scores[:, valid_classes]
            )
        return scores

    def _pool_class_logits(
        self,
        class_logits: torch.Tensor,
        frame_scores: Optional[torch.Tensor] = None,
        topk_ratio: float = 0.25,
    ) -> torch.Tensor:
        if class_logits.dim() == 1:
            return class_logits.float()
        if class_logits.numel() == 0:
            return torch.zeros(len(self.class_names) - 1, device=self.runtime_device)
        if frame_scores is None or frame_scores.numel() != class_logits.shape[0]:
            return class_logits.mean(dim=0)
        scores = frame_scores.to(class_logits.device).float()
        if scores.numel() <= 1:
            return class_logits.squeeze(0)
        ratio = max(0.01, min(float(topk_ratio), 1.0))
        k = max(1, int(scores.numel() * ratio))
        top_indices = torch.topk(scores, k=k).indices
        top_logits = class_logits[top_indices].mean(dim=0)
        classwise_k = max(
            1,
            min(
                int(class_logits.shape[0] * self.segment_classwise_topk_ratio),
                class_logits.shape[0],
            ),
        )
        classwise_top_logits = torch.topk(class_logits, k=classwise_k, dim=0).values.mean(dim=0)
        weights = torch.softmax(scores, dim=0).unsqueeze(-1)
        weighted_logits = (class_logits * weights).sum(dim=0)
        pooling_weight_sum = (
            self.segment_pool_anomaly_topk_weight
            + self.segment_pool_class_topk_weight
            + self.segment_pool_anomaly_attention_weight
        )
        if pooling_weight_sum <= 0:
            return classwise_top_logits
        return (
            self.segment_pool_anomaly_topk_weight * top_logits
            + self.segment_pool_class_topk_weight * classwise_top_logits
            + self.segment_pool_anomaly_attention_weight * weighted_logits
        ) / pooling_weight_sum

    @staticmethod
    def _merge_event_class_logits(aggregated_logits: torch.Tensor, event_class_logits: torch.Tensor) -> torch.Tensor:
        event_logits = event_class_logits.to(aggregated_logits.device, dtype=aggregated_logits.dtype)
        if event_logits.dim() > 1:
            event_logits = event_logits.mean(dim=0)
        return 0.75 * aggregated_logits + 0.25 * event_logits

    def _format_multilabel_prediction(self, class_probs: torch.Tensor) -> str:
        scored = [
            (self.class_names[index + 1], float(score))
            for index, score in enumerate(class_probs.detach().cpu().tolist())
        ]
        selected = [item for item in scored if item[1] >= self.class_threshold]
        if not selected:
            selected = [max(scored, key=lambda item: item[1])]
        selected = sorted(selected, key=lambda item: item[1], reverse=True)[: self.max_predicted_classes]
        selected = [class_name for class_name, _ in selected]
        return ";".join(selected)

    def _class_score_dict(self, class_probs: torch.Tensor) -> Dict[str, float]:
        return {
            self.class_names[index + 1]: float(score)
            for index, score in enumerate(class_probs.detach().cpu().tolist())
        }

    def _format_class_score_text(self, class_probs: torch.Tensor) -> str:
        scores = self._class_score_dict(class_probs)
        return ";".join(
            f"{class_name}:{score:.4f}"
            for class_name, score in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        )

    @staticmethod
    def _combine_event_score(anomaly_scores, learned_score, temporal_score, flow_outputs) -> float:
        values = torch.as_tensor(list(anomaly_scores), dtype=torch.float32)
        if values.numel() == 0:
            frame_score = 0.0
        else:
            k = max(1, int(values.numel() * 0.25))
            frame_score = float(torch.topk(values, k=k).values.mean().item())
            frame_score = max(0.0, min(1.0, frame_score))
        motion_confidence = float(flow_outputs["motion_confidence"])
        score = 0.55 * frame_score + 0.25 * learned_score + 0.15 * temporal_score + 0.05 * motion_confidence
        return max(0.0, min(1.0, score))

    def forward(self, frame_dir: str):
        return self.forward_training(frame_dir)
