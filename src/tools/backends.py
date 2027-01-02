"""Fold-local callbacks for the paired runner. No study data discovery."""
from functools import partial
import warnings

import numpy as np
import torch
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning

from .alignment import alignment_features, reference_unit
from .checkpoint import load_decoder
from .neural import AlignmentLoss, FrozenMetaWithAdapter
from .windows import fit_feature_scaler, svm_features, _samples


def _training_rows(fit, protocol):
    x, y = map(np.asarray, fit)
    n = len(protocol["gesture_mapping"])
    if (x.ndim != 3 or y.shape != (len(x),) or y.dtype.kind not in "iu"
            or not np.isfinite(x).all() or set(y.tolist()) != set(range(n))):
        raise ValueError("Need finite fit contexts and all mapped classes")
    return x, y.astype(np.int64)


def _predict(examples, score):
    result = {}
    for trial, contexts in examples.items():
        if not contexts:
            raise ValueError("Trial has no scoring endpoints")
        values = score(np.stack(list(contexts.values())))
        result[trial] = dict(zip(contexts, values, strict=True))
    return result


def baseline(fit, validation, protocol):
    """One-vs-rest LinearSVC with native C and a regularized intercept."""
    cfg = protocol["methods"]["baseline"]
    if cfg["classifier"] != "sklearn.svm.LinearSVC":
        raise ValueError("Expected sklearn.svm.LinearSVC")
    if cfg["C"] is None or not 0 < cfg["C"] < np.inf:
        raise ValueError("Set a positive LinearSVC C")
    contexts, labels = _training_rows(fit, protocol)
    features = partial(svm_features, window=protocol["windowing"], features=cfg["features"])
    rows = features(contexts)
    mean, scale = fit_feature_scaler(rows, cfg["features"])
    x = (rows - mean) / scale
    options = {k: cfg[k] for k in ("C", "penalty", "loss", "multi_class", "dual",
                                   "fit_intercept", "intercept_scaling", "tol", "max_iter")}
    model = LinearSVC(**options, random_state=protocol["seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, labels)

    def score(batch):
        return model.decision_function((features(batch) - mean) / scale)

    return partial(_predict, score=score)


def neural(fit, validation, protocol, *, checkpoint, reference, device):
    """Fixed epoch count. Reference is native Meta contexts and Utah-order IDs."""
    cfg = protocol["methods"]["neural"]
    opt = cfg["optimization"]
    batch, epochs = opt["batch_size"], opt["epochs"]
    if (opt["optimizer"] != "AdamW" or not all(isinstance(k, int) and k > 0
                                               for k in (batch, epochs))):
        raise ValueError("Declare AdamW batch size and epochs")
    x, y = _training_rows(fit, protocol)
    torch.manual_seed(protocol["seed"])
    model = FrozenMetaWithAdapter(load_decoder(checkpoint)).to(device).train()
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=opt["learning_rate"],
                                  weight_decay=opt["weight_decay"])
    objective, unit = _reference(reference, protocol, model, batch, device)
    return _fit_trials(x, y, protocol, model, optimizer, objective, unit, device)


def _reference(reference, protocol, model, batch, device):
    cfg = protocol["methods"]["neural"]
    native = torch.as_tensor(reference[0], dtype=torch.float32).detach()
    ids = torch.as_tensor(reference[1])
    if ids.dtype not in (torch.int32, torch.int64) or not len(native):
        raise ValueError("Expected nonempty reference with mapped integer IDs")
    if native.ndim != 3 or native.shape[-1] != model.adapter.samples:
        raise ValueError("Meta reference must use the same context duration")
    ids = ids.to(device=native.device, dtype=torch.long)
    unit = reference_unit(native, cfg["feature_extraction"])
    ref = torch.cat([alignment_features(block, unit, protocol=protocol) for block in native.split(batch)])
    objective = AlignmentLoss(ref, ids).to(device)
    return objective, unit.to(device)


def _fit_trials(x, y, protocol, model, optimizer, objective, unit, device):
    opt = protocol["methods"]["neural"]["optimization"]
    batch, epochs = opt["batch_size"], opt["epochs"]
    # cuDNN eval LSTMs cannot backpropagate to their inputs. Keep Meta in eval.
    with torch.backends.cudnn.flags(enabled=False):
        for _ in range(epochs):
            for indices in torch.randperm(len(y)).split(batch):
                idx = indices.numpy()
                inputs = torch.as_tensor(x[idx], dtype=torch.float32, device=device)
                labels = torch.as_tensor(y[idx], device=device)
                optimizer.zero_grad(set_to_none=True)
                logits, adapted = model(inputs)
                loss = objective(logits[:, :, -1], labels, alignment_features(adapted, unit, protocol=protocol))
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite adapter loss")
                loss.backward()
                optimizer.step()
    model.eval()

    @torch.no_grad()
    def score(contexts):
        signals = torch.as_tensor(contexts, dtype=torch.float32, device=device)
        return torch.cat([model(block)[0][:, :, -1].sigmoid().cpu()
                          for block in signals.split(batch)]).numpy()

    return partial(_predict, score=score)


def fit_continuous_pair(blocks, protocol, *, checkpoint, reference, device):
    """Fit on the same development blocks. Return two label-free scoring functions."""
    blocks = tuple(blocks)
    baseline_score = continuous_baseline(blocks, protocol)
    neural_score = continuous_neural(blocks, protocol, checkpoint=checkpoint,
                                     reference=reference, device=device)
    return neural_score, baseline_score


def _ends(signal, window):
    cfg = window["continuous"]
    hz = window["sample_rate_hz"]
    kernel = cfg["decoder_kernel_samples"]
    if (signal.ndim != 2 or not kernel <= signal.shape[1] <= _samples(cfg["sequence_ms"], hz)
            or not np.isfinite(signal).all()):
        raise ValueError("Invalid continuous EMG block")
    return np.arange(kernel, signal.shape[1] + 1, _samples(window["stride_ms"], hz))


def _checked_blocks(blocks, protocol):
    classes = len(protocol["gesture_mapping"])
    positives = np.zeros(classes, dtype=int)
    count = 0
    fit = []
    for signal, times, rows, y in blocks:
        ends = _ends(signal, protocol["windowing"])
        if (times.shape != ends.shape or not np.array_equal(times-times[0], ends-ends[0])
                or rows.ndim != 1 or rows.dtype.kind not in "iu"
                or np.any(rows[1:] <= rows[:-1]) or np.any(rows < 0) or np.any(rows >= len(ends))
                or y.shape != (classes, len(rows)) or not np.isin(y, [0, 1]).all()):
            raise ValueError("Inconsistent continuous grid, mask or targets")
        if len(rows):
            positives += y.sum(1).astype(int)
            count += len(rows)
            fit.append((signal, ends[rows], rows, y))
    if np.any(positives == 0) or np.any(positives == count):
        raise ValueError("Each gesture needs positives and negatives")
    return fit


def _rolling_features(signal, ends, window, features):
    """Trailing feature chunks; average only observed samples at block start."""
    hz = window["sample_rate_hz"]
    width = _samples(window["context_ms"], hz)
    chunk = _samples(features["chunk_ms"], hz)
    if width % chunk or chunk < 3:
        raise ValueError("Invalid rolling feature chunks")
    x = signal.T.astype(np.float64)
    dx = np.diff(x, axis=0)
    right = np.maximum(0, ends[:, None] - np.arange(width-chunk, -1, -chunk))
    left = np.maximum(0, right-chunk)

    def average(values):
        # Differences require one or two preceding samples inside the same chunk.
        stop = np.maximum(left, right - (len(x)-len(values)))
        sums = np.pad(values.cumsum(0, dtype=float), ((1, 0), (0, 0)))
        return (sums[stop]-sums[left]) / np.maximum(1, stop-left)[..., None]

    columns = {
        "mav": average(abs(x)),
        "rms": np.sqrt(average(x*x)),
        "mean_absolute_difference": average(abs(dx)),
        "zero_crossing_rate": average(x[:-1]*x[1:] < 0),
        "slope_sign_change_rate": average(dx[:-1]*dx[1:] < 0),
    }
    return np.concatenate([columns[k] for k in features["order"]], axis=2).reshape(len(ends), -1)


def continuous_baseline(blocks, protocol):
    """Fit independent binary margins; background is negative for every gesture."""
    cfg = protocol["methods"]["baseline"]
    window = protocol["windowing"]
    if cfg["classifier"] != "sklearn.svm.LinearSVC" or not cfg["C"] or not 0 < cfg["C"] < np.inf:
        raise ValueError("Declare LinearSVC and positive C")
    fit = _checked_blocks(blocks, protocol)
    features = partial(_rolling_features, window=window, features=cfg["features"])
    # Avoid retaining a second fold-sized matrix while stacking blocks.
    x = None
    offset = 0
    for signal, ends, _, _ in fit:
        block = features(signal, ends)
        if x is None:
            x = np.empty((sum(len(item[1]) for item in fit), block.shape[1]))
        x[offset:offset+len(block)] = block
        offset += len(block)
    y = np.concatenate([targets for _, _, _, targets in fit], axis=1)
    mean, scale = fit_feature_scaler(x, cfg["features"])
    x -= mean
    x /= scale
    options = {k: cfg[k] for k in ("C", "penalty", "loss", "multi_class", "dual",
                                   "fit_intercept", "intercept_scaling", "tol", "max_iter")}
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        models = [LinearSVC(**options, random_state=protocol["seed"]).fit(x, labels) for labels in y]

    def score(signal):
        rows = (features(signal, _ends(signal, window)) - mean) / scale
        return np.column_stack([model.decision_function(rows) for model in models])

    return score


def _sequence_loss(model, group, objective, unit, protocol, device):
    """BCE on known rows only. Align complete trailing contexts at positive rows."""
    logits, truth, contexts, labels = [], [], [], []
    width = model.adapter.samples
    for signal, ends, rows, y in group:
        x = torch.as_tensor(signal, dtype=torch.float32, device=device)
        output, adapted = model(x.unsqueeze(0))
        logits.append(output[0, :, rows])
        truth.append(torch.as_tensor(y, dtype=torch.float32, device=device))
        for gesture, col in zip(*np.nonzero(y)):
            end = ends[col]
            if end >= width:
                contexts.append(adapted[0, :, end-width:end])
                labels.append(gesture)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.cat(logits, 1), torch.cat(truth, 1))
    if contexts:
        features = alignment_features(torch.stack(contexts), unit, protocol=protocol)
        loss = loss + objective.penalty(features, torch.tensor(labels, dtype=torch.long, device=device))
    return loss


def continuous_neural(blocks, protocol, *, checkpoint, reference, device):
    """Train only the adapter. Score every timestamp without passing labels or masks."""
    window = protocol["windowing"]
    continuous = window["continuous"]
    opt = protocol["methods"]["neural"]["optimization"]
    batch, epochs = opt["batch_size"], opt["epochs"]
    if (continuous["task_loss"] != "binary_cross_entropy_with_logits"
            or opt["optimizer"] != "AdamW" or not all(isinstance(v, int) and v > 0
                                                      for v in (batch, epochs))):
        raise ValueError("Declare continuous BCE, optimizer, batch size and epochs")
    fit = _checked_blocks(blocks, protocol)
    torch.manual_seed(protocol["seed"])
    decoder = load_decoder(checkpoint)
    if (decoder.left_context + 1 != continuous["decoder_kernel_samples"]
            or decoder.stride != _samples(window["stride_ms"], window["sample_rate_hz"])):
        raise ValueError("Decoder and continuous grid disagree")
    model = FrozenMetaWithAdapter(decoder, continuous=True).to(device).train()
    objective, unit = _reference(reference, protocol, model, batch, device)
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=opt["learning_rate"],
                                  weight_decay=opt["weight_decay"])
    with torch.backends.cudnn.flags(enabled=False):
        for _ in range(epochs):
            for indices in torch.randperm(len(fit)).split(batch):
                optimizer.zero_grad(set_to_none=True)
                group = [fit[i] for i in indices.tolist()]
                loss = _sequence_loss(model, group, objective, unit, protocol, device)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite sequence loss")
                loss.backward()
                optimizer.step()
    model.eval()

    @torch.no_grad()
    def score(signal):
        _ends(signal, window)
        x = torch.as_tensor(signal, dtype=torch.float32, device=device)
        return model(x.unsqueeze(0))[0][0].T.sigmoid().cpu().numpy()

    return score
