"""Differentiable channel-window features shared by Meta and adapted Utah."""
import torch



def reference_unit(meta, cfg):
    """Only native reference signals determine the soft histogram scale."""
    step = max(1, len(meta) // cfg["reference_sample_target"])
    values = meta.detach()[::step].abs()
    return values.quantile(cfg["reference_quantile"]).clamp_min(cfg["unit_floor"])


def alignment_features(x, unit, *, protocol):
    neural = protocol["methods"]["neural"]
    cfg = neural["feature_extraction"]
    window = protocol["windowing"]
    width, remainder = divmod(window["sample_rate_hz"] * cfg["window_ms"], 1000)
    groups = neural["loss"]["groups"]
    if list(groups) != ["MAV", "MFL", "AR4", "soft_histogram"]:
        raise ValueError("Unexpected alignment group order")
    if (remainder or x.ndim != 3 or x.shape[1] != neural["adapter_architecture"]["output_channels"]
            or not x.shape[-1] or x.shape[-1] % width or not 0 < unit < float("inf")):
        raise ValueError("Expected complete Meta channel-windows and a positive scale")
    z = x.unfold(-1, width, width).flatten(1, 2)
    mav = z.abs().mean(-1, keepdim=True)
    energy = z.diff().square().sum(-1, keepdim=True)
    mfl = energy.clamp_min(cfg["mfl_squared_floor"]).sqrt().log10()

    order = groups["AR4"]
    lag = (z - z.mean(-1, keepdim=True)).unfold(-1, order + 1, 1)
    design = lag[..., :-1].flip(-1)
    gram = design.mT @ design
    power = gram.diagonal(dim1=-2, dim2=-1).mean(-1)
    ridge = (power * cfg["ridge_fraction"]).clamp_min(cfg["ridge_floor"])
    eye = torch.eye(order, device=x.device, dtype=x.dtype)
    ar = torch.linalg.solve(gram + ridge[..., None, None] * eye,
                            design.mT @ lag[..., -1:]).squeeze(-1)

    limit = cfg["histogram_extent"]
    edges = torch.linspace(-limit, limit, groups["soft_histogram"] - 1,
                           device=x.device, dtype=x.dtype)
    above = ((z[..., None] / unit - edges) / cfg["histogram_temperature"]).sigmoid().mean(-2)
    hist = torch.cat((1 - above[..., :1], -above.diff(), above[..., -1:]), -1)
    return torch.cat((mav, mfl, ar, hist), -1)
