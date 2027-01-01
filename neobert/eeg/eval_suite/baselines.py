"""Supervised & classical EEG baselines (CSP+LDA and EEGNet, Lawhern 2018)."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg, signal as sp_signal
import torch
from torch import nn
from torch.nn import functional as F

from ..benchmark import apply_confound_filter

__all__ = ["CSPLDABaseline", "EEGNet", "EEGNetBaseline"]


def _bandpass_filter(
    x: np.ndarray,
    sfreq: float,
    band: Tuple[float, float],
) -> np.ndarray:
    low, high = float(band[0]), float(band[1])
    nyq = 0.5 * float(sfreq)
    high = min(high, 0.95 * nyq)
    if low <= 0.0 or low >= high:
        return x.astype(np.float64, copy=False)
    sos = sp_signal.butter(4, [low / nyq, high / nyq], btype="bandpass", output="sos")
    padlen = min(3 * (2 * len(sos) + 1), max(1, x.shape[-1] - 1))
    return sp_signal.sosfiltfilt(sos, x.astype(np.float64), axis=-1, padlen=padlen)


def _trial_cov(x: np.ndarray, reg: float = 1e-2) -> np.ndarray:
    """Trace-normalized regularized spatial covariance ``(C, C)``."""
    xc = x - x.mean(axis=-1, keepdims=True)
    cov = xc @ xc.T
    tr = float(np.trace(cov))
    if tr > 1e-12:
        cov = cov / tr
    c = cov.shape[0]
    return (1.0 - reg) * cov + reg * (np.eye(c, dtype=np.float64) / float(c))


class CSPLDABaseline:
    """Multi-class One-vs-Rest Filter-Bank CSP + regularized LDA/LogReg."""

    def __init__(
        self,
        *,
        sfreq: float,
        bands: Tuple[Tuple[float, float], ...] = ((8.0, 12.0), (12.0, 30.0)),
        n_components: int = 2,
        reg: float = 0.05,
        confound_filter: str = "none",
    ) -> None:
        self.sfreq = float(sfreq)
        self.bands = tuple(bands)
        self.n_components = int(n_components)
        self.reg = float(reg)
        self.confound_filter = str(confound_filter)
        self._filters: List[np.ndarray] = []
        self._clf: Optional[object] = None
        self._scaler: Optional[object] = None
        self.classes_: Optional[np.ndarray] = None

    def _prepare(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if self.confound_filter != "none":
            arr = apply_confound_filter(arr, self.sfreq, mode=self.confound_filter)
        return arr

    def _fit_csp_binary(self, covs: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
        c0 = covs[y_bin == 0].mean(axis=0)
        c1 = covs[y_bin == 1].mean(axis=0)
        c_sum = c0 + c1
        eigvals, eigvecs = linalg.eigh(c0, c_sum)
        order = np.argsort(eigvals)
        k = min(self.n_components, max(1, eigvecs.shape[1] // 2))
        picked = np.concatenate([order[:k], order[-k:]])
        return eigvecs[:, picked].T  # (2k, C)

    def _project_logvar(self, x_band: np.ndarray, filters: np.ndarray) -> np.ndarray:
        feats = np.empty((x_band.shape[0], filters.shape[0]), dtype=np.float64)
        for i in range(x_band.shape[0]):
            proj = filters @ x_band[i]
            var = np.var(proj, axis=-1)
            denom = max(float(np.sum(var)), 1e-12)
            feats[i] = np.log(np.maximum(var / denom, 1e-12))
        return feats

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "CSPLDABaseline":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.preprocessing import StandardScaler

        x = self._prepare(x_train)
        y = np.asarray(y_train, dtype=np.int64).reshape(-1)
        self.classes_ = np.unique(y)
        self._filters = []
        feat_blocks = []

        for band in self.bands:
            xb = _bandpass_filter(x, self.sfreq, band)
            covs = np.stack([_trial_cov(xb[i], reg=self.reg) for i in range(xb.shape[0])], axis=0)
            if self.classes_.size == 2:
                y_bin = (y == self.classes_[1]).astype(np.int64)
                w = self._fit_csp_binary(covs, y_bin)
                self._filters.append(w)
                feat_blocks.append(self._project_logvar(xb, w))
            else:
                band_ws = []
                for cls in self.classes_:
                    y_bin = (y == cls).astype(np.int64)
                    w = self._fit_csp_binary(covs, y_bin)
                    band_ws.append(w)
                    feat_blocks.append(self._project_logvar(xb, w))
                self._filters.append(np.concatenate(band_ws, axis=0))

        feat = np.concatenate(feat_blocks, axis=1)
        scaler = StandardScaler()
        feat_s = scaler.fit_transform(feat)
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(feat_s, y)
        self._scaler = scaler
        self._clf = clf
        return self

    def _transform(self, x_raw: np.ndarray) -> np.ndarray:
        x = self._prepare(x_raw)
        feat_blocks = []
        for band, w in zip(self.bands, self._filters):
            xb = _bandpass_filter(x, self.sfreq, band)
            feat_blocks.append(self._project_logvar(xb, w))
        return self._scaler.transform(np.concatenate(feat_blocks, axis=1))

    def predict_proba(self, x_test: np.ndarray) -> np.ndarray:
        return np.asarray(self._clf.predict_proba(self._transform(x_test)), dtype=np.float64)

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        return np.asarray(self._clf.predict(self._transform(x_test)), dtype=np.int64)


class EEGNet(nn.Module):
    """Compact EEGNet-8,2 architecture (Lawhern et al., 2018)."""

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_outputs: int,
        *,
        f1: int = 8,
        d: int = 2,
        f2: int = 16,
        kernel_length: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        k1 = max(3, int(kernel_length))
        if k1 % 2 == 0:
            k1 += 1
        self.conv_time = nn.Conv2d(1, f1, (1, k1), padding=(0, k1 // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(f1)
        self.conv_spatial = nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False)
        self.bn2 = nn.BatchNorm2d(f1 * d)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        self.sep_dw = nn.Conv2d(f1 * d, f1 * d, (1, 15), padding=(0, 7), groups=f1 * d, bias=False)
        self.sep_pw = nn.Conv2d(f1 * d, f2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(f2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat = self._forward_features(dummy)
            flat_dim = int(feat.numel())
        self.classifier = nn.Linear(flat_dim, int(n_outputs))

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn1(self.conv_time(x))
        x = self.bn2(self.conv_spatial(x))
        x = F.elu(x)
        x = self.drop1(self.pool1(x))
        x = self.bn3(self.sep_pw(self.sep_dw(x)))
        x = F.elu(x)
        x = self.drop2(self.pool2(x))
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.classifier(self._forward_features(x))


class EEGNetBaseline:
    """Trainer wrapper for ``EEGNet`` supporting classification & regression."""

    def __init__(
        self,
        *,
        sfreq: float,
        num_outputs: int,
        task_type: str = "classification",
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        seed: int = 42,
        device: Optional[str] = None,
        confound_filter: str = "none",
    ) -> None:
        self.sfreq = float(sfreq)
        self.num_outputs = int(num_outputs)
        self.task_type = str(task_type)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.confound_filter = str(confound_filter)
        self.model: Optional[EEGNet] = None
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None

    def _prepare(self, x: np.ndarray, fit_stats: bool = False) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if self.confound_filter != "none":
            arr = apply_confound_filter(arr, self.sfreq, mode=self.confound_filter)
        if fit_stats:
            self._mean = arr.mean(axis=(0, 2), keepdims=True)
            self._std = np.maximum(arr.std(axis=(0, 2), keepdims=True), 1e-6)
        return (arr - self._mean) / self._std

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "EEGNetBaseline":
        x_tr = self._prepare(x_train, fit_stats=True)
        n, c, t = x_tr.shape
        torch.manual_seed(self.seed)
        model = EEGNet(
            n_channels=c,
            n_samples=t,
            n_outputs=self.num_outputs,
            kernel_length=max(16, int(round(self.sfreq * 0.25))),
        ).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        xt = torch.from_numpy(x_tr).float()
        yt = (
            torch.from_numpy(np.asarray(y_train, dtype=np.int64))
            if self.task_type == "classification"
            else torch.from_numpy(np.asarray(y_train, dtype=np.float32))
        )
        has_val = x_val is not None and y_val is not None and len(x_val) > 0
        if has_val:
            xv = torch.from_numpy(self._prepare(x_val, fit_stats=False)).float()
            yv = (
                torch.from_numpy(np.asarray(y_val, dtype=np.int64))
                if self.task_type == "classification"
                else torch.from_numpy(np.asarray(y_val, dtype=np.float32))
            )
        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        gen = torch.Generator().manual_seed(self.seed)
        val_bs = max(64, self.batch_size)

        for _ in range(self.epochs):
            model.train()
            order = torch.randperm(n, generator=gen)
            for start in range(0, n, self.batch_size):
                idx = order[start : start + self.batch_size]
                bx = xt[idx].to(self.device)
                by = yt[idx].to(self.device)
                out = model(bx)
                if self.task_type == "classification":
                    loss = F.cross_entropy(out, by)
                else:
                    loss = F.mse_loss(out.squeeze(-1) if out.shape[-1] == 1 else out, by)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if has_val:
                model.eval()
                vloss_sum = 0.0
                vcount = int(xv.shape[0])
                with torch.no_grad():
                    for start in range(0, vcount, val_bs):
                        end = min(vcount, start + val_bs)
                        vo = model(xv[start:end].to(self.device))
                        vb_y = yv[start:end].to(self.device)
                        vl = (
                            float(F.cross_entropy(vo, vb_y).item())
                            if self.task_type == "classification"
                            else float(F.mse_loss(vo.squeeze(-1) if vo.shape[-1] == 1 else vo, vb_y).item())
                        )
                        vloss_sum += vl * float(end - start)
                vloss = vloss_sum / float(vcount)
                if vloss < best_val:
                    best_val = vloss
                    best_state = copy.deepcopy(model.state_dict())
        if has_val:
            model.load_state_dict(best_state)
        self.model = model.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, x_test: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(self._prepare(x_test, fit_stats=False)).float().to(self.device)
        self.model.eval()
        probs = []
        for start in range(0, xt.shape[0], max(64, self.batch_size)):
            logits = self.model(xt[start : start + max(64, self.batch_size)])
            probs.append(F.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(probs, axis=0)

    @torch.no_grad()
    def predict(self, x_test: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(self._prepare(x_test, fit_stats=False)).float().to(self.device)
        self.model.eval()
        outs = []
        for start in range(0, xt.shape[0], max(64, self.batch_size)):
            o = self.model(xt[start : start + max(64, self.batch_size)])
            if self.task_type == "classification":
                outs.append(o.argmax(dim=-1).cpu().numpy())
            else:
                outs.append((o.squeeze(-1) if o.shape[-1] == 1 else o).cpu().numpy())
        return np.concatenate(outs, axis=0)
