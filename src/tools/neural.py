"""Utah adapter and frozen discrete-gesture decoder. The decoder stays in evaluation mode."""
import torch
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from .study import meta_output_ids, model_signal_settings, neural_settings


def _pointwise(inputs, outputs, *, bias):
    return weight_norm(nn.Conv1d(inputs, outputs, 1, bias=bias))


class PointwiseGroupNorm(nn.GroupNorm):
    """Normalize channel groups independently at each sample, never over time."""
    def forward(self, x):
        b, c, t = x.shape
        return super().forward(x.transpose(1, 2).reshape(b*t, c)).reshape(b, t, c).transpose(1, 2)


class TemporalLayer(nn.Module):
    def __init__(self, cfg, dilation):
        super().__init__()
        n, k = cfg["hidden_channels"], cfg["kernel_size"]
        if k % 2 != 1:
            raise ValueError("Expected an odd temporal kernel")
        causal = cfg["continuous"]
        self.left = dilation * (k - 1) if causal else 0
        self.depthwise = weight_norm(nn.Conv1d(
            n, n, k, dilation=dilation, padding=0 if causal else dilation * (k - 1) // 2,
            groups=n, bias=False))
        self.pointwise = _pointwise(n, n, bias=False)
        self.norm = (PointwiseGroupNorm if causal else nn.GroupNorm)(cfg["norm_groups"], n)
        self.activation = nn.SiLU()

    def forward(self, x):
        if self.left:
            x = nn.functional.pad(x, (self.left, 0))
        return self.activation(self.norm(self.pointwise(self.depthwise(x))))


class ResidualBlock(nn.Module):
    def __init__(self, cfg, dilation):
        super().__init__()
        self.temporal_1 = TemporalLayer(cfg, dilation)
        self.temporal_2 = TemporalLayer(cfg, dilation)
        self.residual_scale = nn.Parameter(torch.tensor(cfg["initial_residual_scale"]))

    def forward(self, x):
        return x + self.residual_scale * self.temporal_2(self.temporal_1(x))


class Adapter(nn.Module):
    def __init__(self, *, continuous=False):
        super().__init__()
        cfg = neural_settings()["adapter_architecture"]
        cfg["continuous"] = self.continuous = continuous
        signal = model_signal_settings()
        self.channels = len(signal["retained_channels"])
        self.samples, remainder = divmod(signal["context_ms"] * signal["sample_rate_hz"], 1000)
        if remainder:
            raise ValueError("Expected whole context samples")
        n = cfg["hidden_channels"]
        self.input_projection = nn.Sequential(
            _pointwise(self.channels, n, bias=False),
            (PointwiseGroupNorm if continuous else nn.GroupNorm)(cfg["norm_groups"], n), nn.SiLU())
        self.temporal_stack = nn.Sequential(
            *(ResidualBlock(cfg, d) for d in cfg["dilations"]))
        self.output_projection = _pointwise(n, cfg["output_channels"], bias=True)
        self.output_gain = nn.Parameter(torch.tensor(cfg["initial_output_gain"]))

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != self.channels or (
                not self.continuous and x.shape[2] != self.samples):
            raise ValueError("Expected batch x retained channels x context samples")
        return self.output_gain * self.output_projection(
            self.temporal_stack(self.input_projection(x)))


class FrozenMetaWithAdapter(nn.Module):
    """Supply Meta's raw network, which already applies Reinhard compression."""
    def __init__(self, decoder, *, continuous=False):
        super().__init__()
        self.adapter = Adapter(continuous=continuous)
        self.meta_model = decoder.requires_grad_(False).eval()
        self.register_buffer("outputs", torch.tensor(meta_output_ids()), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.meta_model.eval()
        return self

    def forward(self, x):
        adapted = self.adapter(x)
        # Do not use no_grad: gradients must reach the adapter through Meta.
        # Shift the convolution grid, not the input context or labels. The
        # last valid kernel then ends on the very last observed sample.
        stride = self.meta_model.stride
        kernel = self.meta_model.left_context + 1
        if adapted.shape[-1] < kernel or stride < 1:
            raise ValueError("Invalid decoder timing")
        phase = 0 if self.adapter.continuous else (adapted.shape[-1] - kernel) % stride
        logits = self.meta_model(adapted[..., phase:])
        return logits.index_select(1, self.outputs), adapted


class AlignmentLoss(nn.Module):
    """Inputs: endpoint logits and [example, channel-window, coordinate] features.

    Reference rows are fixed native Meta features with Utah-order class IDs.
    Construct once per fold, never from held-out Utah data.
    """
    def __init__(self, reference, labels):
        super().__init__()
        cfg = neural_settings()["loss"]
        self.widths = tuple(cfg["groups"].values())
        self.minimum = cfg["minimum_channel_windows_per_gesture"]
        self.eps = cfg["sd_epsilon"]
        self.weight = cfg["weight_per_group"]
        self.classes = len(meta_output_ids())
        self._check(reference, labels)
        rows = reference.detach()
        self.register_buffer("center", rows.mean((0, 1)))
        self.register_buffer("scale", self._sd(rows.flatten(0, 1)))
        normalized = (rows - self.center) / self.scale
        means, sds = [], []
        for gesture in range(self.classes):
            group = normalized[labels == gesture].flatten(0, 1)
            if len(group) < self.minimum:
                raise ValueError("Insufficient Meta reference for a gesture")
            means.append(group.mean(0))
            sds.append(self._sd(group))
        self.register_buffer("means", torch.stack(means))
        self.register_buffer("sds", torch.stack(sds))

    def _check(self, features, labels):
        if (features.ndim != 3 or features.shape[-1] != sum(self.widths)
                or labels.shape != (len(features),) or labels.dtype != torch.long
                or not len(labels) or not torch.isfinite(features).all()
                or not ((labels >= 0) & (labels < self.classes)).all()):
            raise ValueError("Invalid feature rows or gesture IDs")

    def _sd(self, rows):
        return (rows.var(0, correction=1) + self.eps).sqrt()

    def forward(self, logits, labels, features):
        self._check(features, labels)
        if logits.shape != (len(labels), self.classes):
            raise ValueError("Expected one mapped logit vector per example")
        return nn.functional.cross_entropy(logits, labels) + self.penalty(features, labels)

    def penalty(self, features, labels):
        self._check(features, labels)
        normalized = (features - self.center) / self.scale
        errors = []
        for gesture in range(self.classes):
            rows = normalized[labels == gesture].flatten(0, 1)
            if len(rows) >= self.minimum:
                errors.append((rows.mean(0) - self.means[gesture]).square()
                              + (self._sd(rows) - self.sds[gesture]).square())
        if not errors:
            return features.new_zeros(())
        coordinates = torch.stack(errors).mean(0)
        return self.weight * sum(group.mean() for group in coordinates.split(self.widths))
