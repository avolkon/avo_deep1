"""Модели классификации: логистическая регрессия и MLP на PyTorch."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from avo_deep1 import config


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _to_dense_batch(X, indices: np.ndarray) -> np.ndarray:
    if sparse.issparse(X):
        return X[indices].toarray().astype(np.float32)
    return np.asarray(X[indices], dtype=np.float32)


class MLPBinary(nn.Module):
    """Полносвязная сеть для бинарной классификации."""

    def __init__(self, in_dim: int, hidden_layers: tuple[int, ...], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


ARCHITECTURES: dict[str, dict] = {
    "A": {"hidden_layers": (64,), "dropout": 0.3},
    "B": {"hidden_layers": (128, 64), "dropout": 0.3},
    "C": {"hidden_layers": (256, 128), "dropout": 0.5},
}


@dataclass
class TrainResult:
    """Результат обучения модели."""

    name: str
    train_metrics: dict
    val_metrics: dict
    train_time_sec: float
    history: list[dict] = field(default_factory=list)
    model: object | None = None
    scaler: StandardScaler | None = None
    n_params: int | None = None


def _fit_scaler_dense(
    X_train,
    use_sparse: bool,
) -> tuple[StandardScaler | None, Callable]:
    if use_sparse:
        return None, lambda X, idx: _to_dense_batch(X, idx)
    scaler = StandardScaler()
    Xd = np.asarray(X_train, dtype=np.float32)
    scaler.fit(Xd)
    return scaler, lambda X, idx: scaler.transform(np.asarray(X[idx]))


def train_logistic(
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    seed: int,
    use_scaler: bool = True,
) -> TrainResult:
    """Логистическая регрессия на выбранных векторах."""
    from avo_deep1.evaluation import compute_metrics, prob_to_pred

    use_sparse = sparse.issparse(X_train)
    t0 = time.perf_counter()
    scaler = None
    if use_sparse:
        clf = LogisticRegression(
            max_iter=config.LOGISTIC_MAX_ITER,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        prob_tr = clf.predict_proba(X_train)[:, 1]
        prob_va = clf.predict_proba(X_val)[:, 1]
    else:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
        Xva = scaler.transform(np.asarray(X_val, dtype=np.float64))
        clf = LogisticRegression(
            max_iter=config.LOGISTIC_MAX_ITER,
            random_state=seed,
        )
        clf.fit(Xtr, y_train)
        prob_tr = clf.predict_proba(Xtr)[:, 1]
        prob_va = clf.predict_proba(Xva)[:, 1]

    pred_tr = prob_to_pred(prob_tr)
    pred_va = prob_to_pred(prob_va)
    elapsed = time.perf_counter() - t0
    return TrainResult(
        name="logistic_regression",
        train_metrics=compute_metrics(y_train, pred_tr, prob_tr),
        val_metrics=compute_metrics(y_val, pred_va, prob_va),
        train_time_sec=elapsed,
        model=clf,
        scaler=scaler,
    )


def train_mlp(
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    arch_key: str,
    seed: int,
    device: torch.device | None = None,
) -> TrainResult:
    """Обучает MLP с ранней остановкой по validation loss."""
    from avo_deep1.evaluation import compute_metrics, prob_to_pred

    set_seeds(seed)
    device = device or get_device()
    use_sparse = sparse.issparse(X_train)
    spec = ARCHITECTURES[arch_key]
    if use_sparse:
        in_dim = X_train.shape[1]
    else:
        in_dim = np.asarray(X_train).shape[1]

    net = MLPBinary(in_dim, spec["hidden_layers"], spec["dropout"]).to(device)
    n_params = net.count_params()

    if use_sparse:
        Xtr = _to_dense_batch(X_train, np.arange(len(y_train)))
        Xva = _to_dense_batch(X_val, np.arange(len(y_val)))
    else:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(
            np.asarray(X_train, dtype=np.float32)
        )
        Xva = scaler.transform(np.asarray(X_val, dtype=np.float32))

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)
    yva_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    opt = torch.optim.Adam(
        net.parameters(),
        lr=config.MLP_LR,
        weight_decay=config.MLP_WEIGHT_DECAY,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_state = None
    best_val_loss = float("inf")
    patience_left = config.MLP_PATIENCE
    history: list[dict] = []
    t0 = time.perf_counter()
    n = len(y_train)
    bs = config.MLP_BATCH_SIZE

    for epoch in range(config.MLP_MAX_EPOCHS):
        net.train()
        perm = np.random.permutation(n)
        train_loss = 0.0
        for start in range(0, n, bs):
            idx = perm[start: start + bs]
            xb = Xtr_t[idx]
            yb = ytr_t[idx]
            opt.zero_grad()
            logits = net(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * len(idx)
        train_loss /= n

        net.eval()
        with torch.no_grad():
            val_logits = net(Xva_t)
            val_loss = loss_fn(val_logits, yva_t).item()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        })

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            patience_left = config.MLP_PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state:
        net.load_state_dict(best_state)

    net.eval()
    with torch.no_grad():
        prob_tr = torch.sigmoid(net(Xtr_t)).cpu().numpy()
        prob_va = torch.sigmoid(net(Xva_t)).cpu().numpy()

    pred_tr = prob_to_pred(prob_tr)
    pred_va = prob_to_pred(prob_va)
    elapsed = time.perf_counter() - t0

    res_scaler = None if use_sparse else scaler
    return TrainResult(
        name=f"mlp_{arch_key}",
        train_metrics=compute_metrics(y_train, pred_tr, prob_tr),
        val_metrics=compute_metrics(y_val, pred_va, prob_va),
        train_time_sec=elapsed,
        history=history,
        model=net,
        scaler=res_scaler,
        n_params=n_params,
    )


def predict_mlp(
    result: TrainResult,
    X,
    device: torch.device | None = None,
) -> np.ndarray:
    """Вероятности FAKE для MLP."""
    device = device or get_device()
    net = result.model
    assert isinstance(net, MLPBinary)
    use_sparse = sparse.issparse(X)
    if use_sparse:
        Xd = _to_dense_batch(X, np.arange(X.shape[0]))
    elif result.scaler is not None:
        Xd = result.scaler.transform(np.asarray(X, dtype=np.float32))
    else:
        Xd = np.asarray(X, dtype=np.float32)
    Xt = torch.tensor(Xd, dtype=torch.float32, device=device)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(Xt)).cpu().numpy()


def predict_logistic(
    result: TrainResult,
    X,
) -> np.ndarray:
    clf = result.model
    assert isinstance(clf, LogisticRegression)
    if result.scaler is not None:
        X = result.scaler.transform(np.asarray(X, dtype=np.float64))
    return clf.predict_proba(X)[:, 1]