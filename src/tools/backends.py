"""Fold-local callbacks for the paired runner. No study data discovery."""
from functools import partial

import numpy as np
import torch
from scipy.optimize import minimize

from .alignment import alignment_features, reference_unit
from .checkpoint import load_decoder
from .neural import AlignmentLoss, FrozenMetaWithAdapter
from .windows import fit_feature_scaler, svm_features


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


def _binary_objective(params, x, signs, c):
    weights = params[:-1]
    margin = np.maximum(0, 1 - signs * (x @ weights + params[-1]))
    cost = 0.5 * (weights @ weights) + c * (margin @ margin) / len(x)
    grad = -2 * c * signs * margin / len(x)
    return cost, np.r_[weights + x.T @ grad, grad.sum()]


def baseline(fit, validation, protocol):
    """Fixed C, no validation tuning. Intercepts are not penalized."""
    cfg = protocol["methods"]["baseline"]
    c = cfg["C"]
    if c is None or not 0 < c < np.inf:
        raise ValueError("Set a positive SVM C")
    if (cfg["classifier"], cfg["multiclass"], cfg["penalty"], cfg["loss"],
            cfg["regularize_intercept"]) != (
            "linear_svm", "one_vs_rest", "l2", "mean_squared_hinge", False):
        raise ValueError("Unsupported SVM specification")
    contexts, labels = _training_rows(fit, protocol)
    features = partial(svm_features, window=protocol["windowing"], features=cfg["features"])
    rows = features(contexts)
    mean, scale = fit_feature_scaler(rows, cfg["features"])
    x = (rows - mean) / scale
    models = []
    for gesture in range(len(protocol["gesture_mapping"])):
        signs = np.where(labels == gesture, 1., -1.)
        sol = minimize(_binary_objective, np.zeros(x.shape[1] + 1),
                       args=(x, signs, c), jac=True, method="L-BFGS-B")
        if not sol.success:
            raise RuntimeError(sol.message)
        models.append(sol.x)
    params = np.stack(models)

    def score(batch):
        return ((features(batch) - mean) / scale) @ params[:, :-1].T + params[:, -1]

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
    unit = unit.to(device)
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
