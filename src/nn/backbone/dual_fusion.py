"""Dual PResNet backbone with modality-scale graph calibration."""

import torch
import torch.nn as nn

from ...core import register
from .msgc import ConvFusionBlock, ModalityScaleGraphController
from .presnet import PResNet

__all__ = ["DualPResNetFusion"]


@register()
class DualPResNetFusion(nn.Module):
    """Run independent RGB/IR backbones and fuse P3-P5 features with MSGC."""

    def __init__(
        self,
        depth,
        variant="d",
        num_stages=4,
        return_idx=(1, 2, 3),
        act="relu",
        freeze_at=-1,
        freeze_norm=True,
        pretrained=False,
        fusion_type="msgc",
        msgc_hidden_dim=128,
        msgc_groups=16,
        msgc_rho_max=0.15,
        msgc_rho_init=0.02,
        msgc_layers=1,
        msgc_edge_dropout=0.1,
        msgc_freq_detach=True,
        msgc_node_stats="avg_max_freq_lh",
        msgc_freq_descriptor="fft",
        msgc_freq_mask_mode="hard",
        msgc_cross_scale_edges=False,
        msgc_relation_gate=False,
        msgc_freq_relation=False,
        msgc_hf_exchange_mode="none",
        graph_dropout=0.0,
    ):
        super().__init__()
        if str(fusion_type).lower() not in {"msgc", "msgc_group", "msgc_scalar"}:
            raise ValueError("This public backbone supports only MSGC fusion.")
        final_settings = {
            "msgc_node_stats": (msgc_node_stats, "avg_max_freq_lh"),
            "msgc_freq_descriptor": (msgc_freq_descriptor, "fft"),
            "msgc_freq_mask_mode": (msgc_freq_mask_mode, "hard"),
            "msgc_cross_scale_edges": (msgc_cross_scale_edges, False),
            "msgc_relation_gate": (msgc_relation_gate, False),
            "msgc_freq_relation": (msgc_freq_relation, False),
            "msgc_hf_exchange_mode": (msgc_hf_exchange_mode, "none"),
        }
        for name, (value, expected) in final_settings.items():
            if value != expected:
                raise ValueError(
                    f"The main-model release requires {name}={expected!r}, got {value!r}."
                )

        backbone_args = dict(
            depth=depth,
            variant=variant,
            num_stages=num_stages,
            return_idx=list(return_idx),
            act=act,
            freeze_at=freeze_at,
            freeze_norm=freeze_norm,
            pretrained=pretrained,
        )
        self.visible_backbone = PResNet(**backbone_args)
        self.infrared_backbone = PResNet(**backbone_args)
        self.out_channels = self.visible_backbone.out_channels
        self.out_strides = self.visible_backbone.out_strides
        if len(self.out_channels) != 3:
            raise ValueError("MSGC requires return_idx to provide exactly P3, P4, and P5.")

        self.fusion_blocks = nn.ModuleList([
            ConvFusionBlock(channel, act=act) for channel in self.out_channels
        ])
        self.graph_fusion_blocks = nn.ModuleList([
            ConvFusionBlock(channel, act=act) for channel in self.out_channels
        ])
        self.fusion_controller = ModalityScaleGraphController(
            channels=self.out_channels,
            hidden_dim=msgc_hidden_dim,
            groups=msgc_groups,
            rho_max=msgc_rho_max,
            rho_init=msgc_rho_init,
            num_layers=msgc_layers,
            dropout=graph_dropout,
            edge_dropout=msgc_edge_dropout,
            freq_detach=msgc_freq_detach,
            act=act,
        )

    @staticmethod
    def _split_inputs(inputs):
        if isinstance(inputs, dict):
            if "visible" not in inputs or "infrared" not in inputs:
                raise KeyError("Dual input dictionaries require 'visible' and 'infrared'.")
            return inputs["visible"], inputs["infrared"]
        if isinstance(inputs, (tuple, list)) and len(inputs) == 2:
            return inputs[0], inputs[1]
        if torch.is_tensor(inputs) and inputs.ndim == 4 and inputs.shape[1] == 6:
            return inputs[:, :3], inputs[:, 3:]
        raise TypeError("Expected paired tensors, a visible/infrared dict, or a six-channel tensor.")

    def forward(self, inputs):
        visible, infrared = self._split_inputs(inputs)
        visible_features = self.visible_backbone(visible)
        infrared_features = self.infrared_backbone(infrared)
        base_features = [
            fusion(visible_feature, infrared_feature)
            for fusion, visible_feature, infrared_feature in zip(
                self.fusion_blocks,
                visible_features,
                infrared_features,
            )
        ]
        return self.fusion_controller(
            visible_features,
            infrared_features,
            base_features,
            self.graph_fusion_blocks,
        )
