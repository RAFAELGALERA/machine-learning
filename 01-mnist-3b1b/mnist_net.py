"""
Rede Neural do Zero em NumPy para o dataset MNIST (28x28 = 784 pixels).
Inspirada na série de Deep Learning do 3Blue1Brown, com arquitetura configurável.
"""

from __future__ import annotations

import gzip
import os
import struct
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np

MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

MNIST_MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
]


def get_data_dir() -> Path:
    return Path(__file__).resolve().parent / "data"


def is_mnist_downloaded() -> bool:
    data_dir = get_data_dir()
    return all((data_dir / fname).exists() for fname in MNIST_FILES.values())


def download_mnist(progress_cb: Callable[[str], None] | None = None) -> Path:
    """Baixa os 4 arquivos oficiais do MNIST (60k treino + 10k teste)."""
    data_dir = get_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    for key, filename in MNIST_FILES.items():
        dest = data_dir / filename
        if dest.exists() and dest.stat().st_size > 1000:
            continue

        last_err: Exception | None = None
        for mirror in MNIST_MIRRORS:
            url = mirror + filename
            if progress_cb:
                progress_cb(f"Baixando {filename} de {mirror}...")
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "Armilar-ML-Lab/1.0"}
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                dest.write_bytes(data)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                continue

        if last_err is not None:
            raise RuntimeError(
                f"Falha ao baixar {filename} de todos os mirrors: {last_err}"
            )

    if progress_cb:
        progress_cb("Dataset MNIST pronto!")
    return data_dir


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Arquivo de imagens inválido (magic={magic})")
        buf = f.read(rows * cols * num)
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(num, rows * cols)
        return arr.astype(np.float32) / 255.0


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Arquivo de rótulos inválido (magic={magic})")
        buf = f.read(num)
        return np.frombuffer(buf, dtype=np.uint8)


def load_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carrega (X_train, y_train, X_test, y_test) normalizados entre 0 e 1."""
    if not is_mnist_downloaded():
        download_mnist()
    data_dir = get_data_dir()
    x_train = _read_idx_images(data_dir / MNIST_FILES["train_images"])
    y_train = _read_idx_labels(data_dir / MNIST_FILES["train_labels"])
    x_test = _read_idx_images(data_dir / MNIST_FILES["test_images"])
    y_test = _read_idx_labels(data_dir / MNIST_FILES["test_labels"])
    return x_train, y_train, x_test, y_test


def center_digit_28x28(pixels_784: np.ndarray) -> np.ndarray:
    """Centraliza o dígito pelo centro de massa (como o pré-processamento oficial do MNIST)."""
    img = np.clip(np.asarray(pixels_784, dtype=np.float32).reshape(28, 28), 0.0, 1.0)
    total = float(img.sum())
    if total < 1e-3:
        return img.reshape(784)

    ys, xs = np.indices((28, 28))
    cy = float((ys * img).sum() / total)
    cx = float((xs * img).sum() / total)

    shift_y = int(round(13.5 - cy))
    shift_x = int(round(13.5 - cx))

    shifted = np.zeros_like(img)
    y_src_start = max(0, -shift_y)
    y_src_end = min(28, 28 - shift_y)
    x_src_start = max(0, -shift_x)
    x_src_end = min(28, 28 - shift_x)

    y_dst_start = max(0, shift_y)
    y_dst_end = y_dst_start + (y_src_end - y_src_start)
    x_dst_start = max(0, shift_x)
    x_dst_end = x_dst_start + (x_src_end - x_src_start)

    if y_src_end > y_src_start and x_src_end > x_src_start:
        shifted[y_dst_start:y_dst_end, x_dst_start:x_dst_end] = img[
            y_src_start:y_src_end, x_src_start:x_src_end
        ]
    return shifted.reshape(784)


class NeuralNetwork:
    """
    Rede Neural MLP configurável (ex: [784, 16, 16, 10] ou [784, 24, 18, 10]).
    Usa Softmax + Cross-Entropy na saída e ReLU ou Sigmoid nas camadas ocultas.
    """

    def __init__(
        self,
        hidden_layers: list[int] | None = None,
        activation: str = "relu",
        seed: int | None = None,
    ) -> None:
        if hidden_layers is None:
            hidden_layers = [16, 16]
        self.hidden_layers = [int(h) for h in hidden_layers]
        self.layer_sizes = [784, *self.hidden_layers, 10]
        self.activation = activation if activation in ("relu", "sigmoid") else "relu"
        self.rng = np.random.default_rng(seed)

        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.trained_epochs = 0
        self.history: list[dict[str, float]] = []
        self._init_parameters()

    def _init_parameters(self) -> None:
        self.weights = []
        self.biases = []
        for idx in range(len(self.layer_sizes) - 1):
            fan_in = self.layer_sizes[idx]
            fan_out = self.layer_sizes[idx + 1]
            is_last = idx == len(self.layer_sizes) - 2
            if self.activation == "relu" and not is_last:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            w = (self.rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float32)
            b = np.zeros((1, fan_out), dtype=np.float32)
            self.weights.append(w)
            self.biases.append(b)

    def total_parameters(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))

    def _act(self, z: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(0.0, z)
        z_clip = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-z_clip))

    def _act_deriv(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (z > 0.0).astype(np.float32)
        return a * (1.0 - a)

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z_shift = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shift)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(
        self, x: np.ndarray
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Retorna (activations, pre_activations) para todas as camadas."""
        activations = [x]
        zs: list[np.ndarray] = []
        a = x
        num_layers = len(self.weights)
        for i in range(num_layers):
            z = a @ self.weights[i] + self.biases[i]
            zs.append(z)
            if i == num_layers - 1:
                a = self._softmax(z)
            else:
                a = self._act(z)
            activations.append(a)
        return activations, zs

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        activations, _ = self.forward(x)
        return activations[-1]

    def predict_single(
        self, pixels_784: np.ndarray, auto_center: bool = True
    ) -> dict[str, Any]:
        vec = np.asarray(pixels_784, dtype=np.float32).reshape(784)
        processed = center_digit_28x28(vec) if auto_center else np.clip(vec, 0.0, 1.0)
        activations, _ = self.forward(processed.reshape(1, 784))
        probs = activations[-1][0]
        pred = int(np.argmax(probs))

        # Normaliza ativações ocultas para visualização (0..1)
        hidden_vis: list[list[float]] = []
        for a in activations[1:-1]:
            arr = a[0]
            max_v = float(np.max(arr))
            if max_v > 1e-6:
                norm = (arr / max_v).tolist()
            else:
                norm = arr.tolist()
            hidden_vis.append([round(float(v), 4) for v in norm])

        return {
            "prediction": pred,
            "confidence": round(float(probs[pred]), 6),
            "probabilities": [round(float(p), 6) for p in probs.tolist()],
            "hidden_activations": hidden_vis,
            "processed_input": [round(float(v), 3) for v in processed.tolist()],
            "layer_sizes": self.layer_sizes,
        }

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Retorna (loss, accuracy) no conjunto fornecido."""
        probs = self.predict_proba(x)
        n = x.shape[0]
        correct_probs = np.clip(probs[np.arange(n), y], 1e-9, 1.0)
        loss = float(-np.mean(np.log(correct_probs)))
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y))
        return loss, acc

    def train_epoch(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        learning_rate: float = 0.1,
        batch_size: int = 64,
    ) -> float:
        n = x_train.shape[0]
        indices = self.rng.permutation(n)
        num_layers = len(self.weights)
        total_loss = 0.0
        batches = 0

        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            xb = x_train[batch_idx]
            yb = y_train[batch_idx]
            m = xb.shape[0]

            activations, zs = self.forward(xb)
            probs = activations[-1]

            correct_probs = np.clip(probs[np.arange(m), yb], 1e-9, 1.0)
            total_loss += float(-np.mean(np.log(correct_probs)))
            batches += 1

            # Gradiente da camada de saída (Softmax + Cross-Entropy)
            dz = probs.copy()
            dz[np.arange(m), yb] -= 1.0
            dz /= m

            for i in range(num_layers - 1, -1, -1):
                dw = activations[i].T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    dz = da_prev * self._act_deriv(zs[i - 1], activations[i])

                self.weights[i] -= learning_rate * dw
                self.biases[i] -= learning_rate * db

        self.trained_epochs += 1
        return total_loss / max(1, batches)

    def summary(self) -> dict[str, Any]:
        return {
            "layer_sizes": self.layer_sizes,
            "hidden_layers": self.hidden_layers,
            "activation": self.activation,
            "total_parameters": self.total_parameters(),
            "trained_epochs": self.trained_epochs,
            "history": self.history,
        }
