"""Frozen-trunk constrained probes and leave-one-subject-out evaluation.

EEGPT's linear probe uses max-norm constrained layers and a two-layer head
(``downstream/Modules/Network/utils.py:35-62`` and
``downstream/linear_probe_EEGPT_BCIC2A.py``), evaluates with LOSO, and reports
balanced accuracy / Cohen's kappa / F1.  The same recipe is kept here for pooled
EEG features, without a scikit-learn dependency.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "ConstrainedLinear",
    "EEGProbe",
    "AttentiveProbe",
    "EEGLinearRegressionProbe",
    "pool_features",
    "extract_features",
    "extract_token_features",
    "fit_probe",
    "evaluate_probe",
    "loso_probe",
    "fit_attentive_probe",
    "evaluate_attentive_probe",
    "loso_attentive_probe",
    "fit_sklearn_linear_probe",
    "fit_regression_probe",
    "evaluate_regression_probe",
    "loso_regression_probe",
]


class ConstrainedLinear(nn.Linear):
    """Linear layer whose rows have L2 norm at most ``max_norm``.

    The effective weight is constrained in ``forward`` (so a parameter that
    grew past the budget never changes the function) and ``constrain`` projects
    the parameter in place after an optimizer step, matching EEGPT's
    ``LinearWithConstraint``.
    """

    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if max_norm <= 0:
            raise ValueError("max_norm must be positive")
        self.max_norm = float(max_norm)

    def _scale(self) -> torch.Tensor:
        norm = self.weight.detach().norm(dim=1, keepdim=True)
        return (self.max_norm / norm.clamp_min(1e-12)).clamp(max=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight * self._scale(), self.bias)

    @torch.no_grad()
    def constrain(self) -> "ConstrainedLinear":
        self.weight.mul_(self._scale())
        return self


class EEGProbe(nn.Module):
    """Two-layer max-norm probe with dropout (EEGPT downstream recipe)."""

    def __init__(
        self,
        hidden_size: int,
        num_classes: int,
        hidden: int = 64,
        dropout: float = 0.5,
        max_norm: float = 1.0,
        output_max_norm: float = 0.25,
        normalize: bool = True,
    ):
        super().__init__()
        if hidden_size < 1 or hidden < 1 or num_classes < 1:
            raise ValueError("probe dimensions must be positive")
        self.norm = nn.LayerNorm(hidden_size) if normalize else nn.Identity()
        self.fc1 = ConstrainedLinear(hidden_size, hidden, max_norm=max_norm)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = ConstrainedLinear(
            hidden, num_classes, max_norm=output_max_norm
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.act(self.fc1(self.norm(x)))))

    @torch.no_grad()
    def constrain(self) -> "EEGProbe":
        self.fc1.constrain()
        self.fc2.constrain()
        return self


class AttentiveProbe(nn.Module):
    """Cross-attention pooling probe (V-JEPA / EEGPT downstream recipe).

    A small bank of learnable queries cross-attends to the frozen token
    sequence ``(B, N, D)`` (respecting ``valid``), concatenates the attended
    query slots, and feeds them into a two-layer max-norm constrained head.
    """

    def __init__(
        self,
        hidden_size: int,
        num_classes: int,
        num_queries: int = 4,
        num_heads: int = 4,
        hidden: int = 64,
        dropout: float = 0.5,
        max_norm: float = 1.0,
        output_max_norm: float = 0.25,
        normalize: bool = True,
    ):
        super().__init__()
        if hidden_size < 1 or hidden < 1 or num_classes < 1:
            raise ValueError("probe dimensions must be positive")
        if num_queries < 1:
            raise ValueError("num_queries must be >= 1")
        if num_heads < 1 or hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.hidden_size = int(hidden_size)
        self.num_queries = int(num_queries)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_size // self.num_heads

        self.norm = nn.LayerNorm(hidden_size) if normalize else nn.Identity()
        self.queries = nn.Parameter(
            torch.randn(1, self.num_queries, self.hidden_size) * 0.02
        )
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.kv_proj = nn.Linear(
            self.hidden_size, 2 * self.hidden_size, bias=False
        )
        self.out_proj = nn.Linear(
            self.hidden_size, self.hidden_size, bias=False
        )
        self.fc1 = ConstrainedLinear(
            self.num_queries * self.hidden_size, hidden, max_norm=max_norm
        )
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = ConstrainedLinear(
            hidden, num_classes, max_norm=output_max_norm
        )

    def forward(
        self, x: torch.Tensor, valid: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError("x must be (batch, tokens, hidden)")
        batch, tokens, hidden = x.shape
        if hidden != self.hidden_size:
            raise ValueError("token hidden size does not match probe")
        h = self.norm(x)
        q = (
            self.q_proj(self.queries.expand(batch, -1, -1))
            .reshape(batch, self.num_queries, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
        )
        kv = self.kv_proj(h).reshape(
            batch, tokens, 2, self.num_heads, self.head_dim
        )
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        k = k.to(q.dtype)
        v = v.to(q.dtype)

        attn_mask = None
        if valid is not None:
            if valid.dtype != torch.bool:
                raise TypeError("valid must be a boolean tensor")
            valid = valid.to(device=x.device)
            if valid.dim() == 3:
                valid = valid.reshape(batch, tokens)
            if tuple(valid.shape) != (batch, tokens):
                raise ValueError("valid must be (batch, tokens)")
            safe = valid | ~valid.any(dim=-1, keepdim=True)
            attn_mask = safe[:, None, None, :]

        if q.device.type == "mps" and torch.is_autocast_enabled("mps"):
            with torch.autocast(device_type="mps", enabled=False):
                pooled = F.scaled_dot_product_attention(
                    q.float(), k.float(), v.float(), attn_mask=attn_mask
                ).to(q.dtype)
        else:
            pooled = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask
            )
        pooled = pooled.transpose(1, 2).reshape(
            batch, self.num_queries, self.hidden_size
        )
        pooled = self.out_proj(pooled).reshape(
            batch, self.num_queries * self.hidden_size
        )
        return self.fc2(self.dropout(self.act(self.fc1(pooled))))

    @torch.no_grad()
    def constrain(self) -> "AttentiveProbe":
        self.fc1.constrain()
        self.fc2.constrain()
        return self


def pool_features(
    hidden: torch.Tensor, valid: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Masked mean over tokens, as the frozen probe's input."""
    if hidden.dim() == 2:
        return hidden
    if hidden.dim() != 3:
        raise ValueError("hidden must be (batch, tokens, hidden)")
    if valid is None:
        return hidden.mean(dim=1)
    if valid.dtype != torch.bool:
        raise TypeError("valid must be a boolean tensor")
    valid = valid.to(device=hidden.device)
    if valid.dim() == 3:
        valid = valid.reshape(valid.shape[0], -1)
    if valid.shape != hidden.shape[:2]:
        raise ValueError("valid must be (batch, tokens) or (batch, T, C)")
    weights = valid.to(hidden.dtype).unsqueeze(-1)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _field(batch: Any, names: Tuple[str, ...]) -> Optional[Any]:
    if isinstance(batch, Mapping):
        for name in names:
            if name in batch:
                return batch[name]
        return None
    for name in names:
        value = getattr(batch, name, None)
        if value is not None:
            return value
    return None


def _as_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(value)


def _select_layers(
    states: Sequence[torch.Tensor], layers: Optional[Sequence[int]]
) -> Tuple[torch.Tensor, ...]:
    if layers is None:
        return (states[-1],)
    indices = tuple(int(i) for i in layers)
    if not indices:
        raise ValueError("layers must not be empty")
    return tuple(states[i] for i in indices)


@torch.no_grad()
def extract_features(
    trunk: nn.Module,
    dataloader,
    device: Optional[torch.device] = None,
    layers: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Pool frozen-trunk features from ``EEGBatch`` or mapping batches.

    Pass ``layers`` (e.g. ``(-4, -3, -2, -1)``) to concatenate pooled features
    across multiple trunk depths; defaults to the final state ``states[-1]``.
    Labels are read from ``labels`` / ``label`` / ``y`` / ``targets`` and
    subjects from ``subject_ids`` / ``subjects`` / ``subject`` when present.
    """
    if device is None:
        parameter = next(trunk.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
    trunk.eval()
    features, labels, subjects = [], [], []
    saw_labels = False
    saw_subjects = False
    for batch in dataloader:
        patches = _field(batch, ("patches",))
        coords = _field(batch, ("coords",))
        if patches is None or coords is None:
            raise ValueError("batches must contain patches and coords")
        if patches.dim() != 4 or coords.dim() != 4:
            raise ValueError("patches and coords must be (B, T, C, ...)")
        batch_size, times, channels = patches.shape[:3]
        valid = _field(batch, ("valid",))
        if valid is None:
            valid = torch.ones(
                batch_size, times, channels, dtype=torch.bool
            )
        valid = valid.to(device).reshape(batch_size, times * channels)
        patches = patches.to(device).reshape(
            batch_size, times * channels, patches.shape[-1]
        )
        coords = coords.to(device).reshape(
            batch_size, times * channels, coords.shape[-1]
        )
        states = trunk(
            patches,
            coords=coords,
            mask=None,
            valid=valid,
            grid=(times, channels),
        )
        states = getattr(states, "hidden_states", states)
        selected = _select_layers(states, layers)
        pooled = torch.cat(
            [pool_features(state, valid).float() for state in selected], dim=-1
        )
        features.append(pooled)

        label = _field(batch, ("labels", "label", "y", "targets"))
        if label is not None:
            labels.append(_as_tensor(label).reshape(batch_size))
            saw_labels = True
        subject = _field(batch, ("subject_ids", "subjects", "subject"))
        if subject is not None:
            subjects.append(_as_tensor(subject).reshape(batch_size))
            saw_subjects = True

    if not features:
        raise ValueError("dataloader produced no batches")
    if saw_labels and len(labels) != len(features):
        raise ValueError("labels must be present in every batch or none")
    if saw_subjects and len(subjects) != len(features):
        raise ValueError("subjects must be present in every batch or none")
    return (
        torch.cat(features, dim=0),
        torch.cat(labels, dim=0) if saw_labels else None,
        torch.cat(subjects, dim=0) if saw_subjects else None,
    )


@torch.no_grad()
def extract_token_features(
    trunk: nn.Module,
    dataloader,
    device: Optional[torch.device] = None,
    layers: Optional[Sequence[int]] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Extract unpooled frozen-trunk token states for :class:`AttentiveProbe`.

    Returns ``(tokens, valid, labels, subjects)`` where ``tokens`` is
    ``(samples, max_tokens, dim)`` and ``valid`` is ``(samples, max_tokens)``.
    """
    if device is None:
        parameter = next(trunk.parameters(), None)
        device = parameter.device if parameter is not None else torch.device("cpu")
    trunk.eval()
    token_chunks, valid_chunks, labels, subjects = [], [], [], []
    saw_labels = False
    saw_subjects = False
    for batch in dataloader:
        patches = _field(batch, ("patches",))
        coords = _field(batch, ("coords",))
        if patches is None or coords is None:
            raise ValueError("batches must contain patches and coords")
        if patches.dim() != 4 or coords.dim() != 4:
            raise ValueError("patches and coords must be (B, T, C, ...)")
        batch_size, times, channels = patches.shape[:3]
        valid = _field(batch, ("valid",))
        if valid is None:
            valid = torch.ones(
                batch_size, times, channels, dtype=torch.bool
            )
        valid = valid.to(device).reshape(batch_size, times * channels)
        patches = patches.to(device).reshape(
            batch_size, times * channels, patches.shape[-1]
        )
        coords = coords.to(device).reshape(
            batch_size, times * channels, coords.shape[-1]
        )
        states = trunk(
            patches,
            coords=coords,
            mask=None,
            valid=valid,
            grid=(times, channels),
        )
        states = getattr(states, "hidden_states", states)
        selected = _select_layers(states, layers)
        tokens = torch.cat([state.float() for state in selected], dim=-1)
        token_chunks.append(tokens)
        valid_chunks.append(valid)

        label = _field(batch, ("labels", "label", "y", "targets"))
        if label is not None:
            labels.append(_as_tensor(label).reshape(batch_size))
            saw_labels = True
        subject = _field(batch, ("subject_ids", "subjects", "subject"))
        if subject is not None:
            subjects.append(_as_tensor(subject).reshape(batch_size))
            saw_subjects = True

    if not token_chunks:
        raise ValueError("dataloader produced no batches")
    if saw_labels and len(labels) != len(token_chunks):
        raise ValueError("labels must be present in every batch or none")
    if saw_subjects and len(subjects) != len(token_chunks):
        raise ValueError("subjects must be present in every batch or none")

    max_tokens = max(chunk.shape[1] for chunk in token_chunks)
    total = sum(chunk.shape[0] for chunk in token_chunks)
    dim = token_chunks[0].shape[-1]
    out_tokens = torch.zeros(total, max_tokens, dim, device=token_chunks[0].device)
    out_valid = torch.zeros(
        total, max_tokens, dtype=torch.bool, device=token_chunks[0].device
    )
    cursor = 0
    for chunk, mask in zip(token_chunks, valid_chunks):
        count, length = chunk.shape[0], chunk.shape[1]
        out_tokens[cursor : cursor + count, :length] = chunk
        out_valid[cursor : cursor + count, :length] = mask
        cursor += count
    return (
        out_tokens,
        out_valid,
        torch.cat(labels, dim=0) if saw_labels else None,
        torch.cat(subjects, dim=0) if saw_subjects else None,
    )


def _select(features: torch.Tensor, index: Optional[torch.Tensor]):
    if index is None:
        return features
    index = index.to(device=features.device)
    if index.dtype == torch.bool:
        return features[index]
    return features[index.long()]


def fit_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    train_index: Optional[torch.Tensor] = None,
    *,
    num_classes: Optional[int] = None,
    hidden: int = 64,
    dropout: float = 0.5,
    max_norm: float = 1.0,
    output_max_norm: float = 0.25,
    normalize: bool = True,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> EEGProbe:
    """Train the constrained probe on a frozen feature matrix."""
    if features.dim() != 2:
        raise ValueError("features must be (samples, hidden)")
    labels = labels.reshape(-1).long()
    if labels.numel() != features.shape[0]:
        raise ValueError("labels must match features")
    if features.shape[0] == 0:
        raise ValueError("features must not be empty")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    if device is None:
        device = features.device
    features = features.to(device).float()
    labels = labels.to(device)
    train_features = _select(features, train_index)
    train_labels = _select(labels, train_index)
    if train_features.shape[0] == 0:
        raise ValueError("training split is empty")
    if num_classes is None:
        num_classes = int(labels.max().item()) + 1
    if train_labels.min() < 0 or train_labels.max() >= num_classes:
        raise ValueError("labels are outside [0, num_classes)")

    torch.manual_seed(seed)
    probe = EEGProbe(
        hidden_size=features.shape[-1],
        num_classes=int(num_classes),
        hidden=hidden,
        dropout=dropout,
        max_norm=max_norm,
        output_max_norm=output_max_norm,
        normalize=normalize,
    ).to(device)
    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=lr, weight_decay=weight_decay
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    count = train_features.shape[0]
    for _ in range(epochs):
        order = torch.randperm(count, device=device, generator=generator)
        for start in range(0, count, batch_size):
            index = order[start : start + batch_size]
            logits = probe(train_features[index])
            loss = F.cross_entropy(logits, train_labels[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            probe.constrain()
    return probe.eval()


def _metrics(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int):
    predictions = predictions.long().reshape(-1)
    targets = targets.long().reshape(-1)
    if targets.numel() == 0:
        raise ValueError("cannot evaluate an empty split")
    count = targets.numel()
    accuracy = (predictions == targets).float().mean().item()

    present = torch.unique(targets)
    recalls = [
        (predictions[targets == label] == label).float().mean()
        for label in present
    ]
    balanced_accuracy = (
        torch.stack(recalls).mean().item() if recalls else 0.0
    )

    confusion = torch.bincount(
        targets * num_classes + predictions,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes).float()
    observed = confusion.diagonal().sum() / count
    expected = (
        confusion.sum(dim=1) * confusion.sum(dim=0)
    ).sum() / float(count * count)
    kappa = (
        (observed - expected) / (1.0 - expected)
        if abs((1.0 - expected).item()) > 1e-12
        else 1.0
    )

    classes = torch.unique(torch.cat((targets, predictions)))
    f1_scores = []
    for label in classes:
        true_positive = (predictions[targets == label] == label).sum().float()
        predicted_positive = (predictions == label).sum().float()
        support = (targets == label).sum().float()
        precision = true_positive / predicted_positive.clamp_min(1.0)
        recall = true_positive / support.clamp_min(1.0)
        f1_scores.append(
            2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
        )
    macro_f1 = torch.stack(f1_scores).mean().item() if f1_scores else 0.0

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "kappa": float(kappa),
        "macro_f1": float(macro_f1),
        "n": int(count),
    }


def _extended_cls_metrics(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> Dict[str, float]:
    from .benchmark import classification_metrics

    probs = F.softmax(logits.float(), dim=-1).detach().cpu().numpy()
    full = classification_metrics(
        targets.detach().cpu().numpy(),
        probs,
        num_classes=num_classes,
    )
    return {
        "normalized_balanced_accuracy": float(full["normalized_balanced_accuracy"]),
        "weighted_f1": float(full["weighted_f1"]),
        "auroc": float(full["auroc"]),
        "auc_pr": float(full["auc_pr"]),
    }


@torch.no_grad()
def evaluate_probe(
    probe: EEGProbe,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    batch_size: int = 256,
    extended_metrics: bool = False,
) -> Dict[str, float]:
    """Evaluate a probe; returns accuracy, balanced accuracy, kappa and F1.

    Pass ``extended_metrics=True`` to also include ``normalized_balanced_accuracy``,
    ``weighted_f1``, ``auroc``, and ``auc_pr``.
    """
    if features.shape[0] == 0:
        raise ValueError("features must not be empty")
    device = next(probe.parameters()).device
    features = features.to(device).float()
    labels = labels.reshape(-1).to(device).long()
    num_classes = probe.fc2.out_features
    logits_all = []
    predictions = []
    probe.eval()
    for start in range(0, features.shape[0], batch_size):
        logits = probe(features[start : start + batch_size])
        predictions.append(logits.argmax(dim=-1))
        if extended_metrics:
            logits_all.append(logits)
    out = _metrics(torch.cat(predictions, dim=0), labels, num_classes)
    if extended_metrics:
        out.update(_extended_cls_metrics(torch.cat(logits_all, dim=0), labels, num_classes))
    return out


def loso_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    subjects: torch.Tensor,
    *,
    extended_metrics: bool = False,
    **probe_kwargs,
) -> Dict[str, object]:
    """Leave-one-subject-out evaluation with per-subject and aggregate metrics.

    ``probe_kwargs`` are forwarded to :func:`fit_probe`; ``seed`` is offset per
    subject so a split cannot accidentally reuse the same initialisation.
    """
    subjects = _as_tensor(subjects).reshape(-1).long()
    labels = labels.reshape(-1).long()
    if subjects.numel() != features.shape[0] or labels.numel() != features.shape[0]:
        raise ValueError("features, labels and subjects must share a length")
    unique = torch.unique(subjects)
    if unique.numel() < 2:
        raise ValueError("LOSO needs at least two subjects")

    per_subject = []
    seed = int(probe_kwargs.pop("seed", 0))
    for offset, subject in enumerate(unique.tolist()):
        test_index = subjects == subject
        train_index = ~test_index
        if not bool(train_index.any()) or not bool(test_index.any()):
            raise ValueError("LOSO split is empty")
        probe = fit_probe(
            features,
            labels,
            train_index,
            seed=seed + offset,
            **probe_kwargs,
        )
        metrics = evaluate_probe(
            probe,
            features[test_index],
            labels[test_index],
            extended_metrics=extended_metrics,
        )
        metrics["subject"] = int(subject)
        per_subject.append(metrics)

    metric_names = [
        name for name in per_subject[0] if name not in ("subject", "n")
    ]
    mean = {
        name: float(torch.tensor([row[name] for row in per_subject]).nanmean().item())
        for name in metric_names
    }
    std = {
        name: float(
            torch.tensor([row[name] for row in per_subject])[
                ~torch.isnan(torch.tensor([row[name] for row in per_subject]))
            ].std(unbiased=False).item()
            if torch.isfinite(torch.tensor([row[name] for row in per_subject])).any()
            else float("nan")
        )
        for name in metric_names
    }
    return {
        "per_subject": per_subject,
        "mean": mean,
        "std": std,
        "num_subjects": int(unique.numel()),
    }


def fit_attentive_probe(
    tokens: torch.Tensor,
    labels: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    train_index: Optional[torch.Tensor] = None,
    *,
    num_classes: Optional[int] = None,
    num_queries: int = 4,
    num_heads: int = 4,
    hidden: int = 64,
    dropout: float = 0.5,
    max_norm: float = 1.0,
    output_max_norm: float = 0.25,
    normalize: bool = True,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> AttentiveProbe:
    """Train an :class:`AttentiveProbe` on frozen token sequences ``(N, T*C, D)``."""
    if tokens.dim() != 3:
        raise ValueError("tokens must be (samples, tokens, hidden)")
    labels = labels.reshape(-1).long()
    if labels.numel() != tokens.shape[0]:
        raise ValueError("labels must match tokens")
    if tokens.shape[0] == 0:
        raise ValueError("tokens must not be empty")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    if device is None:
        device = tokens.device
    # Keep full token tensor on CPU in its input dtype without duplicating the
    # training split; stage on device only when <= 400 MB to avoid MPS sync lag
    # while staying well inside 8 GB unified memory.
    tokens_cpu = tokens.detach().cpu()
    labels_cpu = labels.detach().cpu()
    valid_cpu = valid.detach().cpu() if valid is not None else None
    if train_index is None:
        train_idx = torch.arange(tokens_cpu.shape[0], dtype=torch.long)
    else:
        ti = train_index.detach().cpu()
        if ti.dtype == torch.bool:
            train_idx = torch.nonzero(ti, as_tuple=False).reshape(-1).long()
        else:
            train_idx = ti.reshape(-1).long()
    count = int(train_idx.numel())
    if count == 0:
        raise ValueError("training split is empty")
    if num_classes is None:
        num_classes = int(labels_cpu.max().item()) + 1
    train_labels_check = labels_cpu[train_idx]
    if train_labels_check.min() < 0 or train_labels_check.max() >= num_classes:
        raise ValueError("labels are outside [0, num_classes)")

    est_bytes = count * int(tokens_cpu.shape[1]) * int(tokens_cpu.shape[2]) * int(tokens_cpu.element_size())
    stage_on_device = est_bytes <= 500 * 1024 * 1024
    if stage_on_device:
        train_tokens_dev = tokens_cpu[train_idx].to(device=device)
        train_labels_dev = labels_cpu[train_idx].to(device=device)
        train_valid_dev = valid_cpu[train_idx].to(device=device) if valid_cpu is not None else None
    else:
        train_tokens_dev = None
        train_labels_dev = None
        train_valid_dev = None

    torch.manual_seed(seed)
    probe = AttentiveProbe(
        hidden_size=tokens_cpu.shape[-1],
        num_classes=int(num_classes),
        num_queries=num_queries,
        num_heads=num_heads,
        hidden=hidden,
        dropout=dropout,
        max_norm=max_norm,
        output_max_norm=output_max_norm,
        normalize=normalize,
    ).to(device)
    optimizer = torch.optim.AdamW(
        probe.parameters(), lr=lr, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(count, generator=generator)
        for start in range(0, count, batch_size):
            batch_ord = order[start : start + batch_size]
            if stage_on_device:
                idx_dev = batch_ord.to(device=device)
                batch_x = train_tokens_dev.index_select(0, idx_dev).float()
                batch_y = train_labels_dev.index_select(0, idx_dev)
                batch_valid = (
                    train_valid_dev.index_select(0, idx_dev) if train_valid_dev is not None else None
                )
            else:
                idx_cpu = train_idx[batch_ord]
                batch_x = tokens_cpu[idx_cpu].to(device=device, dtype=torch.float32)
                batch_y = labels_cpu[idx_cpu].to(device=device)
                batch_valid = (
                    valid_cpu[idx_cpu].to(device=device) if valid_cpu is not None else None
                )
            logits = probe(batch_x, batch_valid)
            loss = F.cross_entropy(logits, batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            probe.constrain()
    return probe.eval()


@torch.no_grad()
def evaluate_attentive_probe(
    probe: AttentiveProbe,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    *,
    batch_size: int = 256,
    extended_metrics: bool = False,
) -> Dict[str, float]:
    """Evaluate an :class:`AttentiveProbe`; returns accuracy, bal-acc, kappa, F1."""
    if tokens.shape[0] == 0:
        raise ValueError("tokens must not be empty")
    device = next(probe.parameters()).device
    tokens_cpu = tokens.detach().cpu()
    labels_dev = labels.reshape(-1).to(device).long()
    valid_cpu = valid.detach().cpu() if valid is not None else None
    num_classes = probe.fc2.out_features
    logits_all = []
    predictions = []
    probe.eval()
    for start in range(0, tokens_cpu.shape[0], batch_size):
        batch_x = tokens_cpu[start : start + batch_size].to(device=device, dtype=torch.float32)
        batch_valid = (
            valid_cpu[start : start + batch_size].to(device=device) if valid_cpu is not None else None
        )
        logits = probe(batch_x, batch_valid)
        predictions.append(logits.argmax(dim=-1))
        if extended_metrics:
            logits_all.append(logits)
    out = _metrics(torch.cat(predictions, dim=0), labels_dev, num_classes)
    if extended_metrics:
        out.update(_extended_cls_metrics(torch.cat(logits_all, dim=0), labels_dev, num_classes))
    return out


def loso_attentive_probe(
    tokens: torch.Tensor,
    labels: torch.Tensor,
    subjects: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    *,
    extended_metrics: bool = False,
    **probe_kwargs,
) -> Dict[str, object]:
    """Leave-one-subject-out evaluation for :class:`AttentiveProbe`."""
    subjects = _as_tensor(subjects).reshape(-1).long()
    labels = labels.reshape(-1).long()
    if subjects.numel() != tokens.shape[0] or labels.numel() != tokens.shape[0]:
        raise ValueError("tokens, labels and subjects must share a length")
    unique = torch.unique(subjects)
    if unique.numel() < 2:
        raise ValueError("LOSO needs at least two subjects")

    per_subject = []
    seed = int(probe_kwargs.pop("seed", 0))
    for offset, subject in enumerate(unique.tolist()):
        test_index = subjects == subject
        train_index = ~test_index
        if not bool(train_index.any()) or not bool(test_index.any()):
            raise ValueError("LOSO split is empty")
        probe = fit_attentive_probe(
            tokens,
            labels,
            valid=valid,
            train_index=train_index,
            seed=seed + offset,
            **probe_kwargs,
        )
        test_valid = valid[test_index] if valid is not None else None
        metrics = evaluate_attentive_probe(
            probe,
            tokens[test_index],
            labels[test_index],
            valid=test_valid,
            extended_metrics=extended_metrics,
        )
        metrics["subject"] = int(subject)
        per_subject.append(metrics)

    metric_names = [
        name for name in per_subject[0] if name not in ("subject", "n")
    ]
    mean = {
        name: float(torch.tensor([row[name] for row in per_subject]).nanmean().item())
        for name in metric_names
    }
    std = {
        name: float(
            torch.tensor([row[name] for row in per_subject])[
                ~torch.isnan(torch.tensor([row[name] for row in per_subject]))
            ].std(unbiased=False).item()
            if torch.isfinite(torch.tensor([row[name] for row in per_subject])).any()
            else float("nan")
        )
        for name in metric_names
    }
    return {
        "per_subject": per_subject,
        "mean": mean,
        "std": std,
        "num_subjects": int(unique.numel()),
    }


def fit_sklearn_linear_probe(
    features: Any,
    labels: Any,
    train_index: Optional[Any] = None,
    *,
    subjects: Optional[Any] = None,
    c_grid: Sequence[float] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0),
    inner_folds: int = 4,
    task: str = "classification",
    max_iter: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Pure frozen linear probe (NeuroAtlas / PROTOCOL_v1.0 recipe).

    Fits a train-only ``StandardScaler`` followed by L2 ``LogisticRegression``
    (classification) or ``Ridge`` (regression).  When ``len(c_grid) > 1``, picks
    the best regularisation parameter via inner subject-grouped CV (when
    ``subjects`` provides enough distinct groups) or stratified/K-fold CV.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    x = (
        features.detach().cpu().numpy().astype(np.float64)
        if isinstance(features, torch.Tensor)
        else np.asarray(features, dtype=np.float64)
    )
    y = (
        labels.detach().cpu().numpy().reshape(-1)
        if isinstance(labels, torch.Tensor)
        else np.asarray(labels).reshape(-1)
    )
    if train_index is not None:
        idx = (
            train_index.detach().cpu().numpy()
            if isinstance(train_index, torch.Tensor)
            else np.asarray(train_index)
        )
        x_tr = x[idx]
        y_tr = y[idx]
        s_tr = None
        if subjects is not None:
            s_arr = (
                subjects.detach().cpu().numpy().reshape(-1)
                if isinstance(subjects, torch.Tensor)
                else np.asarray(subjects).reshape(-1)
            )
            s_tr = s_arr[idx]
    else:
        x_tr = x
        y_tr = y
        s_tr = (
            subjects.detach().cpu().numpy().reshape(-1)
            if isinstance(subjects, torch.Tensor)
            else (np.asarray(subjects).reshape(-1) if subjects is not None else None)
        )

    if task not in ("classification", "regression"):
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")
    grid = [float(c) for c in c_grid]
    if not grid:
        raise ValueError("c_grid must not be empty")

    if task == "classification":
        y_tr = y_tr.astype(np.int64)
    else:
        y_tr = y_tr.astype(np.float64)

    def _make_pipe(c_val: float) -> Pipeline:
        if task == "classification":
            clf = LogisticRegression(
                penalty="l2",
                C=c_val,
                solver="lbfgs",
                max_iter=int(max_iter),
                random_state=int(seed),
            )
        else:
            # Ridge alpha corresponds to 1 / C so the same grid direction applies.
            clf = Ridge(alpha=1.0 / max(c_val, 1e-12))
        return Pipeline([("scaler", StandardScaler()), ("model", clf)])

    best_c = grid[0]
    cv_scores: Dict[float, float] = {}
    if len(grid) > 1 and x_tr.shape[0] >= 4:
        n_groups = len(set(s_tr.tolist())) if s_tr is not None else 0
        if s_tr is not None and n_groups >= 2:
            n_splits = min(int(inner_folds), n_groups)
            splitter = list(GroupKFold(n_splits=n_splits).split(x_tr, y_tr, s_tr))
        elif task == "classification":
            _, counts = np.unique(y_tr, return_counts=True)
            min_c = int(counts.min())
            n_splits = min(int(inner_folds), min_c)
            if n_splits >= 2:
                splitter = list(
                    StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed)).split(x_tr, y_tr)
                )
            else:
                splitter = []
        else:
            n_splits = min(int(inner_folds), x_tr.shape[0])
            splitter = (
                list(KFold(n_splits=n_splits, shuffle=True, random_state=int(seed)).split(x_tr))
                if n_splits >= 2
                else []
            )
        if splitter:
            best_score = -float("inf")
            for c_val in sorted(grid):
                fold_scores = []
                for tr_i, va_i in splitter:
                    if task == "classification" and np.unique(y_tr[tr_i]).size < 2:
                        continue
                    pipe = _make_pipe(c_val)
                    pipe.fit(x_tr[tr_i], y_tr[tr_i])
                    pred = pipe.predict(x_tr[va_i])
                    if task == "classification":
                        if s_tr is not None:
                            s_va = s_tr[va_i]
                            s_bas = [
                                float(balanced_accuracy_score(y_tr[va_i][s_va == g], pred[s_va == g]))
                                for g in np.unique(s_va)
                            ]
                            fold_scores.append(float(np.mean(s_bas)))
                        else:
                            fold_scores.append(float(balanced_accuracy_score(y_tr[va_i], pred)))
                    else:
                        fold_scores.append(-float(np.abs(pred - y_tr[va_i]).mean()))
                mean_score = float(np.mean(fold_scores)) if fold_scores else -float("inf")
                cv_scores[c_val] = mean_score
                if mean_score > best_score + 1e-12:
                    best_score = mean_score
                    best_c = c_val

    final_pipe = _make_pipe(best_c)
    final_pipe.fit(x_tr, y_tr)
    return {
        "pipeline": final_pipe,
        "best_c": float(best_c),
        "cv_scores": cv_scores,
        "task": task,
    }


class EEGLinearRegressionProbe(nn.Module):
    """Lightweight LayerNorm + linear head for Brain Age / MoBI regression."""

    def __init__(self, hidden_size: int, out_dim: int = 1, normalize: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size) if normalize else nn.Identity()
        self.head = nn.Linear(hidden_size, int(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.head(self.norm(x))
        return out.squeeze(-1) if out.shape[-1] == 1 else out


def fit_regression_probe(
    features: torch.Tensor,
    targets: torch.Tensor,
    train_index: Optional[torch.Tensor] = None,
    *,
    normalize: bool = True,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-2,
    weight_decay: float = 1e-2,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> EEGLinearRegressionProbe:
    """Train a linear regression probe on frozen features (MSE loss)."""
    if features.dim() != 2:
        raise ValueError("features must be (samples, hidden)")
    targets = targets.float()
    if targets.dim() == 1:
        out_dim = 1
    elif targets.dim() == 2:
        out_dim = int(targets.shape[1])
    else:
        raise ValueError("targets must be 1D or 2D")
    if targets.shape[0] != features.shape[0]:
        raise ValueError("targets length must match features")
    if device is None:
        device = features.device
    features = features.to(device).float()
    targets = targets.to(device)
    x_tr = _select(features, train_index)
    y_tr = _select(targets, train_index)

    torch.manual_seed(seed)
    probe = EEGLinearRegressionProbe(
        hidden_size=features.shape[-1], out_dim=out_dim, normalize=normalize
    ).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator(device=device).manual_seed(seed)
    count = x_tr.shape[0]
    for _ in range(epochs):
        order = torch.randperm(count, device=device, generator=generator)
        for start in range(0, count, batch_size):
            idx = order[start : start + batch_size]
            pred = probe(x_tr[idx])
            loss = F.mse_loss(pred, y_tr[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return probe.eval()


@torch.no_grad()
def evaluate_regression_probe(
    probe: EEGLinearRegressionProbe,
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    subject_ids: Optional[Sequence[Any]] = None,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Evaluate a regression probe with MAE, RMSE, R^2, Pearson r (+ subject MAE)."""
    from .benchmark import regression_metrics

    device = next(probe.parameters()).device
    features = features.to(device).float()
    probe.eval()
    preds = []
    for start in range(0, features.shape[0], batch_size):
        preds.append(probe(features[start : start + batch_size]).detach().cpu())
    pred_np = torch.cat(preds, dim=0).numpy()
    targ_np = (
        targets.detach().cpu().numpy()
        if isinstance(targets, torch.Tensor)
        else targets
    )
    if pred_np.ndim == 2:
        import numpy as np

        yt = np.asarray(targ_np, dtype=np.float64)
        yp = np.asarray(pred_np, dtype=np.float64)
        per_dim = [regression_metrics(yt[:, d], yp[:, d]) for d in range(yt.shape[1])]
        return {
            k: float(np.nanmean([r[k] for r in per_dim]))
            for k in ("mae", "rmse", "r2", "pearson_r")
        } | {"n": int(yt.shape[0])}
    return regression_metrics(targ_np, pred_np, subject_ids=subject_ids)


def loso_regression_probe(
    features: torch.Tensor,
    targets: torch.Tensor,
    subjects: torch.Tensor,
    **probe_kwargs,
) -> Dict[str, object]:
    """Leave-one-subject-out evaluation for :class:`EEGLinearRegressionProbe`."""
    import numpy as np

    subjects = _as_tensor(subjects).reshape(-1).long()
    unique = torch.unique(subjects)
    if unique.numel() < 2:
        raise ValueError("LOSO needs at least two subjects")
    seed = int(probe_kwargs.pop("seed", 0))
    all_true, all_pred, all_subj = [], [], []
    per_subject = []
    for offset, subject in enumerate(unique.tolist()):
        test_idx = subjects == subject
        train_idx = ~test_idx
        probe = fit_regression_probe(features, targets, train_idx, seed=seed + offset, **probe_kwargs)
        metrics = evaluate_regression_probe(probe, features[test_idx], targets[test_idx])
        metrics["subject"] = int(subject)
        per_subject.append(metrics)
        with torch.no_grad():
            dev = next(probe.parameters()).device
            p = probe(features[test_idx].to(dev).float()).detach().cpu().numpy()
        all_true.append(targets[test_idx].detach().cpu().numpy())
        all_pred.append(p)
        all_subj.extend([int(subject)] * int(test_idx.sum().item()))
    yt = np.concatenate(all_true, axis=0)
    yp = np.concatenate(all_pred, axis=0)
    from .benchmark import regression_metrics

    overall = regression_metrics(yt, yp, subject_ids=all_subj) if yt.ndim == 1 else {
        "mae": float(np.mean([r["mae"] for r in per_subject])),
        "rmse": float(np.mean([r["rmse"] for r in per_subject])),
        "r2": float(np.mean([r["r2"] for r in per_subject])),
        "pearson_r": float(np.nanmean([r["pearson_r"] for r in per_subject])),
        "n": int(yt.shape[0]),
    }
    return {
        "per_subject": per_subject,
        "overall": overall,
        "num_subjects": int(unique.numel()),
    }
