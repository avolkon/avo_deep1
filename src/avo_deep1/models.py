"""Модели классификации: логистическая регрессия и MLP на PyTorch."""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from avo_deep1 import config


def set_seeds(seed: int) -> None:
    """Фиксирует сиды NumPy и PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Возвращает CPU или CUDA для PyTorch."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Логистическая регрессия",
    "mlp_A": "MLP-A",
    "mlp_B": "MLP-B",
    "mlp_C": "MLP-C",
}


def display_model_name(internal_name: str) -> str:
    """Русское отображаемое имя модели для печати."""
    return MODEL_DISPLAY_NAMES.get(internal_name, internal_name)


def format_device_label(device: torch.device) -> str:
    """Подпись устройства для отчёта о прогоне."""
    if device.type == "cuda":
        return "видеокарта (GPU)"
    return "процессор (CPU)"


def _to_dense_batch(X, indices: np.ndarray) -> np.ndarray:
    """Извлекает плотный батч по индексам."""
    if sparse.issparse(X):
        return X[indices].toarray().astype(np.float32)
    return np.asarray(X[indices], dtype=np.float32)


class MLPBinary(nn.Module):
    """Полносвязная сеть для бинарной классификации."""

    def __init__(
        self,
        in_dim: int,
        hidden_layers: tuple[int, ...],
        dropout: float,
    ):
        """Собирает слои сети."""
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
        """Прямой проход сети."""
        return self.net(x).squeeze(-1)

    def count_params(self) -> int:
        """Число обучаемых параметров."""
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
    history: list[dict] = field(default_factory=list)
    model: object | None = None
    scaler: StandardScaler | None = None
    n_params: int | None = None
    best_epoch: int = 0
    stopped_epoch: int = 0


def train_logistic(
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    seed: int,
) -> TrainResult:
    """Логистическая регрессия на выбранных векторах."""
    from avo_deep1.evaluation import compute_metrics, prob_to_pred

    use_sparse = sparse.issparse(X_train)
    scaler = None
    if use_sparse:
        clf = LogisticRegression(
            max_iter=config.LOGISTIC_MAX_ITER,
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        prob_tr = clf.predict_proba(X_train)[:, 1]
        prob_va = clf.predict_proba(X_val)[:, 1]
        n_params = int(clf.coef_.size + clf.intercept_.size)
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
        n_params = int(clf.coef_.size + clf.intercept_.size)

    pred_tr = prob_to_pred(prob_tr)
    pred_va = prob_to_pred(prob_va)
    return TrainResult(
        name="logistic_regression",
        train_metrics=compute_metrics(y_train, pred_tr),
        val_metrics=compute_metrics(y_val, pred_va),
        model=clf,
        scaler=scaler,
        n_params=n_params,
    )


def train_mlp(
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    arch_key: str,
    seed: int,
) -> TrainResult:
    """Обучает MLP с ранней остановкой по validation loss."""
    from avo_deep1.evaluation import compute_metrics, prob_to_pred

    set_seeds(seed)
    device = get_device()
    use_sparse = sparse.issparse(X_train)
    spec = ARCHITECTURES[arch_key]
    in_dim = X_train.shape[1] if use_sparse else np.asarray(X_train).shape[1]

    net = MLPBinary(in_dim, spec["hidden_layers"], spec["dropout"]).to(device)
    n_params = net.count_params()

    if use_sparse:
        Xtr = _to_dense_batch(X_train, np.arange(len(y_train)))
        Xva = _to_dense_batch(X_val, np.arange(len(y_val)))
        res_scaler = None
    else:
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(
            np.asarray(X_train, dtype=np.float32)
        )
        Xva = scaler.transform(np.asarray(X_val, dtype=np.float32))
        res_scaler = scaler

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
    n = len(y_train)
    bs = config.MLP_BATCH_SIZE
    best_epoch = 0
    stopped_epoch = 0

    for epoch_idx in range(config.MLP_MAX_EPOCHS):
        epoch = epoch_idx + 1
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
            tr_logits = net(Xtr_t)
            val_logits = net(Xva_t)
            val_loss = loss_fn(val_logits, yva_t).item()
            prob_tr = torch.sigmoid(tr_logits).cpu().numpy()
            prob_va = torch.sigmoid(val_logits).cpu().numpy()

        macro_tr = float(
            f1_score(
                y_train, prob_to_pred(prob_tr), average="macro",
            )
        )
        macro_va = float(
            f1_score(
                y_val, prob_to_pred(prob_va), average="macro",
            )
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "macro_f1_train": round(macro_tr, 4),
            "macro_f1_val": round(macro_va, 4),
        })
        stopped_epoch = epoch

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                k: v.cpu().clone()
                for k, v in net.state_dict().items()
            }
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
    return TrainResult(
        name=f"mlp_{arch_key}",
        train_metrics=compute_metrics(y_train, pred_tr),
        val_metrics=compute_metrics(y_val, pred_va),
        history=history,
        model=net,
        scaler=res_scaler,
        n_params=n_params,
        best_epoch=best_epoch,
        stopped_epoch=stopped_epoch,
    )


def plot_mlp_histories(
    results: list[TrainResult],
    figsize: tuple[float, float] = (14, 4),
):
    """
    Графики train/val loss и macro-F1 по эпохам для нескольких MLP.

    Показывает эпоху лучших весов и эпоху остановки.
    """
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=figsize, squeeze=False)
    for j, res in enumerate(results):
        ep = [h["epoch"] for h in res.history]
        tr_loss = [h["train_loss"] for h in res.history]
        axes[0, j].plot(ep, tr_loss, label="train")
        axes[0, j].plot(ep, [h["val_loss"] for h in res.history], label="val")
        axes[0, j].set_title(
            f"{display_model_name(res.name)}: лучшая эп.{res.best_epoch}, "
            f"остановка эп.{res.stopped_epoch}"
        )
        axes[0, j].set_ylabel("функция потерь")
        axes[0, j].legend(fontsize=8)

        axes[1, j].plot(
            ep, [h["macro_f1_train"] for h in res.history], label="train",
        )
        axes[1, j].plot(
            ep, [h["macro_f1_val"] for h in res.history], label="val",
        )
        axes[1, j].set_xlabel("эпоха")
        axes[1, j].set_ylabel("macro-F1")
        axes[1, j].legend(fontsize=8)
    fig.tight_layout()
    return fig


def predict_mlp(result: TrainResult, X) -> np.ndarray:
    """Вероятности FAKE для MLP."""
    device = get_device()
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


def predict_logistic(result: TrainResult, X) -> np.ndarray:
    """Вероятности FAKE для логрегрессии."""
    clf = result.model
    assert isinstance(clf, LogisticRegression)
    if result.scaler is not None:
        X = result.scaler.transform(np.asarray(X, dtype=np.float64))
    return clf.predict_proba(X)[:, 1]