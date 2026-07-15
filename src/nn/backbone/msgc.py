"""Modality-scale graph calibration for paired RGB-infrared features."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import get_activation
from .presnet import ConvNormLayer

__all__ = ["ConvFusionBlock", "ModalityScaleGraphController"]


class ConvFusionBlock(nn.Module):
    """Project concatenated same-scale RGB/IR features to the original width."""

    def __init__(self, channels: int, act: str = "relu"):
        super().__init__()
        self.proj = ConvNormLayer(channels * 2, channels, 1, 1, act=act)

    def forward(self, visible: torch.Tensor, infrared: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([visible, infrared], dim=1))


class RelationAwareGraphLayer(nn.Module):
    """Single-head attention over self, adjacent-scale, and cross-modal relations."""

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.0,
        edge_dropout: float = 0.1,
        act: str = "relu",
    ):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive.")
        if not 0.0 <= edge_dropout < 1.0:
            raise ValueError("edge_dropout must be in [0, 1).")

        self.hidden_dim = hidden_dim
        self.edge_dropout = edge_dropout
        self.q_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
        self.k_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
        self.v_proj = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(3)])
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            get_activation(act),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

        masks = torch.zeros(3, 6, 6, dtype=torch.bool)
        for node_index in range(6):
            masks[0, node_index, node_index] = True
        for first, second in ((0, 1), (1, 2), (3, 4), (4, 5)):
            masks[1, first, second] = True
            masks[1, second, first] = True
        for first, second in ((0, 3), (1, 4), (2, 5)):
            masks[2, first, second] = True
            masks[2, second, first] = True
        self.register_buffer("edge_masks", masks, persistent=False)
        self._reset_parameters()

    def _reset_parameters(self):
        for projections in (self.q_proj, self.k_proj, self.v_proj):
            for projection in projections:
                nn.init.xavier_uniform_(projection.weight)
                nn.init.zeros_(projection.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        messages = torch.zeros_like(nodes)
        scale = math.sqrt(self.hidden_dim)
        for relation_index in range(3):
            query = self.q_proj[relation_index](nodes)
            key = self.k_proj[relation_index](nodes)
            value = self.v_proj[relation_index](nodes)
            logits = torch.matmul(query, key.transpose(-2, -1)) / scale
            mask = self.edge_masks[relation_index].to(device=nodes.device)
            logits = logits.masked_fill(~mask.unsqueeze(0), torch.finfo(logits.dtype).min)
            attention = F.softmax(logits.float(), dim=-1).to(dtype=nodes.dtype)
            if relation_index > 0 and self.edge_dropout > 0:
                attention = F.dropout(attention, p=self.edge_dropout, training=self.training)
            messages = messages + torch.matmul(attention, value)

        nodes = self.norm1(nodes + self.dropout(self.out_proj(messages)))
        return self.norm2(nodes + self.dropout(self.ffn(nodes)))


class ModalityScaleGraphController(nn.Module):
    """Build six modality-scale nodes and calibrate three base fusion features."""

    def __init__(
        self,
        channels,
        hidden_dim: int = 128,
        groups: int = 16,
        rho_max: float = 0.15,
        rho_init: float = 0.02,
        num_layers: int = 1,
        dropout: float = 0.0,
        edge_dropout: float = 0.1,
        freq_detach: bool = True,
        act: str = "relu",
    ):
        super().__init__()
        if len(channels) != 3:
            raise ValueError("MSGC expects exactly three feature scales.")
        if not 0.0 < rho_init < rho_max:
            raise ValueError("rho_init must be in (0, rho_max).")
        for channel in channels:
            if channel % groups != 0:
                raise ValueError("Every feature width must be divisible by groups.")

        self.channels = list(channels)
        self.hidden_dim = hidden_dim
        self.groups = groups
        self.rho_max = rho_max
        self.rho_init = rho_init
        self.freq_detach = freq_detach

        # Each node concatenates GAP, GMP, low-frequency ratio, and high-frequency ratio.
        self.node_proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(channel * 4, hidden_dim),
                get_activation(act),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for channel in channels
        ])
        self.modality_embed = nn.Parameter(torch.empty(2, hidden_dim))
        self.scale_embed = nn.Parameter(torch.empty(3, hidden_dim))
        self.gnn_layers = nn.ModuleList([
            RelationAwareGraphLayer(
                hidden_dim,
                dropout=dropout,
                edge_dropout=edge_dropout,
                act=act,
            )
            for _ in range(num_layers)
        ])

        relation_dim = hidden_dim * 4
        self.weight_mlp = nn.Sequential(
            nn.Linear(relation_dim, hidden_dim),
            get_activation(act),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2 * groups),
        )
        self.rho_mlp = nn.Sequential(
            nn.Linear(relation_dim, hidden_dim),
            get_activation(act),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.normal_(self.modality_embed, std=0.02)
        nn.init.normal_(self.scale_embed, std=0.02)
        for module in self.node_proj.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.weight_mlp[-1].weight)
        nn.init.zeros_(self.weight_mlp[-1].bias)
        rho_ratio = self.rho_init / self.rho_max
        rho_bias = math.log(rho_ratio / (1.0 - rho_ratio))
        nn.init.zeros_(self.rho_mlp[-1].weight)
        nn.init.constant_(self.rho_mlp[-1].bias, rho_bias)

    def _frequency_ratios(self, feature: torch.Tensor, eps: float = 1e-6):
        source = feature.detach() if self.freq_detach else feature

        def compute():
            spectrum = torch.fft.rfft2(source.float(), norm="ortho")
            magnitude = torch.log1p(spectrum.abs())
            height, frequency_width = magnitude.shape[-2:]
            width = feature.shape[-1]
            fy = torch.fft.fftfreq(height, device=feature.device).abs()
            fx = torch.fft.rfftfreq(width, device=feature.device).abs()
            fy = fy / fy.max().clamp_min(eps)
            fx = fx / fx.max().clamp_min(eps)
            radius = torch.sqrt(fy[:, None].square() + fx[None, :].square()) / math.sqrt(2.0)
            masks = (
                radius <= 0.33,
                (radius > 0.33) & (radius <= 0.66),
                radius > 0.66,
            )
            energies = []
            for mask in masks:
                mask = mask.to(dtype=magnitude.dtype).view(1, 1, height, frequency_width)
                energies.append((magnitude * mask).sum((2, 3)) / mask.sum().clamp_min(eps))
            total = energies[0] + energies[1] + energies[2] + eps
            return (
                (energies[0] / total).to(dtype=feature.dtype),
                (energies[2] / total).to(dtype=feature.dtype),
            )

        if self.freq_detach:
            with torch.no_grad():
                return compute()
        return compute()

    def _build_node(self, feature: torch.Tensor, modality_index: int, scale_index: int):
        low, high = self._frequency_ratios(feature)
        descriptor = torch.cat([
            F.adaptive_avg_pool2d(feature, 1).flatten(1),
            F.adaptive_max_pool2d(feature, 1).flatten(1),
            low,
            high,
        ], dim=1)
        node = self.node_proj[scale_index](descriptor)
        node = node + self.modality_embed[modality_index].view(1, -1)
        return node + self.scale_embed[scale_index].view(1, -1)

    def _expand_group_weight(self, group_weight: torch.Tensor, channels: int):
        return group_weight.repeat_interleave(channels // self.groups, dim=1).unsqueeze(-1).unsqueeze(-1)

    def forward(
        self,
        visible_features,
        infrared_features,
        base_features,
        graph_fusion_blocks: nn.ModuleList,
    ):
        if not all(len(features) == 3 for features in (
            visible_features,
            infrared_features,
            base_features,
            graph_fusion_blocks,
        )):
            raise ValueError("MSGC expects three RGB, IR, base, and graph-fusion features.")

        nodes = [
            self._build_node(feature, 0, scale_index)
            for scale_index, feature in enumerate(visible_features)
        ]
        nodes.extend(
            self._build_node(feature, 1, scale_index)
            for scale_index, feature in enumerate(infrared_features)
        )
        nodes = torch.stack(nodes, dim=1)
        for layer in self.gnn_layers:
            nodes = layer(nodes)

        outputs = []
        for scale_index, (visible, infrared, base, graph_fusion) in enumerate(zip(
            visible_features,
            infrared_features,
            base_features,
            graph_fusion_blocks,
        )):
            rgb_node = nodes[:, scale_index]
            ir_node = nodes[:, scale_index + 3]
            relation = torch.cat([
                rgb_node,
                ir_node,
                rgb_node - ir_node,
                rgb_node * ir_node,
            ], dim=1)
            weights = self.weight_mlp(relation).view(-1, 2, self.groups)
            weights = F.softmax(weights, dim=1)
            rgb_weight = self._expand_group_weight(weights[:, 0], visible.shape[1])
            ir_weight = self._expand_group_weight(weights[:, 1], infrared.shape[1])
            graph_feature = graph_fusion(visible * rgb_weight, infrared * ir_weight)
            rho = self.rho_max * torch.sigmoid(self.rho_mlp(relation))
            rho = rho.view(-1, 1, 1, 1).to(dtype=base.dtype)
            outputs.append(base + rho * (graph_feature - base))
        return outputs
