"""A compact, task-supervised TimesNet implementation for return forecasting.

The implementation follows the TimesNet design: discover dominant periods with
FFT, reshape the one-dimensional sequence into two-dimensional period blocks,
model them with multi-kernel convolutions, and aggregate the period-specific
representations with adaptive weights.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.encoding[:, : x.size(1)]


class InceptionBlock2D(nn.Module):
    """Average several odd-kernel 2-D convolutions, as in TimesNet."""

    def __init__(self, in_channels: int, out_channels: int, kernels: int):
        super().__init__()
        self.convolutions = nn.ModuleList(
            nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i)
            for i in range(kernels)
        )
        for layer in self.convolutions:
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([layer(x) for layer in self.convolutions], dim=-1).mean(-1)


def fft_periods(x: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return batch-shared dominant periods and per-sample period weights."""

    spectrum = torch.fft.rfft(x, dim=1)
    amplitude = spectrum.abs().mean(dim=-1)
    frequency_strength = amplitude.mean(dim=0)
    frequency_strength[0] = 0
    available = max(1, frequency_strength.numel() - 1)
    k = min(top_k, available)
    indices = torch.topk(frequency_strength, k).indices
    indices = indices.clamp_min(1)
    periods = torch.div(x.size(1), indices, rounding_mode="floor").clamp_min(1)
    return periods, amplitude[:, indices]


class TimesBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, top_k: int, kernels: int):
        super().__init__()
        self.top_k = top_k
        self.convolution = nn.Sequential(
            InceptionBlock2D(d_model, d_ff, kernels),
            nn.GELU(),
            InceptionBlock2D(d_ff, d_model, kernels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, channels = x.shape
        periods, weights = fft_periods(x, self.top_k)
        candidates = []
        for period_tensor in periods:
            period = int(period_tensor.item())
            padded_length = math.ceil(length / period) * period
            if padded_length > length:
                padding = x.new_zeros(batch, padded_length - length, channels)
                shaped = torch.cat([x, padding], dim=1)
            else:
                shaped = x
            shaped = shaped.reshape(batch, padded_length // period, period, channels)
            shaped = shaped.permute(0, 3, 1, 2).contiguous()
            shaped = self.convolution(shaped)
            shaped = shaped.permute(0, 2, 3, 1).reshape(batch, padded_length, channels)
            candidates.append(shaped[:, :length])
        stacked = torch.stack(candidates, dim=-1)
        weights = torch.softmax(weights, dim=1)[:, None, None, :]
        return (stacked * weights).sum(dim=-1) + x


class TimesNetForecaster(nn.Module):
    """Forecast future log returns from a single 64-step return history."""

    def __init__(
        self,
        sequence_length: int,
        prediction_length: int,
        d_model: int = 16,
        d_ff: int = 32,
        layers: int = 2,
        top_k: int = 3,
        kernels: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.sequence_length = sequence_length
        self.prediction_length = prediction_length
        total_length = sequence_length + prediction_length
        self.value_embedding = nn.Linear(1, d_model)
        self.position = PositionalEncoding(d_model, total_length)
        self.dropout = nn.Dropout(dropout)
        self.temporal_extension = nn.Linear(sequence_length, total_length)
        self.blocks = nn.ModuleList(
            TimesBlock(d_model, d_ff, top_k, kernels) for _ in range(layers)
        )
        self.normalizations = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(layers))
        self.projection = nn.Linear(d_model, 1)

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if context.ndim != 3 or context.size(1) != self.sequence_length or context.size(2) != 1:
            raise ValueError(
                f"Expected [batch, {self.sequence_length}, 1], got {tuple(context.shape)}"
            )
        means = context.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(context.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
        normalized = (context - means) / stdev
        encoded = self.dropout(self.position(self.value_embedding(normalized)))
        encoded = self.temporal_extension(encoded.transpose(1, 2)).transpose(1, 2)
        for block, normalization in zip(self.blocks, self.normalizations):
            encoded = normalization(block(encoded))
        forecast = self.projection(encoded[:, -self.prediction_length :])
        return forecast * stdev + means

    def configuration(self) -> dict[str, int | float]:
        block = self.blocks[0]
        first = block.convolution[0]
        return {
            "sequence_length": self.sequence_length,
            "prediction_length": self.prediction_length,
            "d_model": self.value_embedding.out_features,
            "d_ff": first.convolutions[0].out_channels,
            "layers": len(self.blocks),
            "top_k": block.top_k,
            "kernels": len(first.convolutions),
            "dropout": self.dropout.p,
        }
