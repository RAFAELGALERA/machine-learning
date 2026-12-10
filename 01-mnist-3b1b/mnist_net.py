"""
Rede Neural do Zero em NumPy para o dataset MNIST (28x28 = 784 pixels).
Inspirada na série de Deep Learning do 3Blue1Brown, com:
- Arquitetura configurável (ex: 784 -> 16 -> 16 -> 10 ou 784 -> 24 -> 18 -> 11)
- Detecção opcional de "Não é um número" (11ª classe ∅ + limiar de confiança/entropia)
"""

from __future__ import annotations

import gzip
import struct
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

    for filename in MNIST_FILES.values():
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


def _draw_segment(
    img: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    thickness: int = 1,
    intensity: float = 0.95,
) -> None:
    steps = max(2, int(max(abs(x1 - x0), abs(y1 - y0)) * 2))
    xs = np.linspace(x0, x1, steps)
    ys = np.linspace(y0, y1, steps)
    for x, y in zip(xs, ys):
        ix, iy = int(round(x)), int(round(y))
        x_lo = max(0, ix - thickness)
        x_hi = min(28, ix + thickness + 1)
        y_lo = max(0, iy - thickness)
        y_hi = min(28, iy + thickness + 1)
        img[y_lo:y_hi, x_lo:x_hi] = np.maximum(img[y_lo:y_hi, x_lo:x_hi], intensity)


def generate_non_digits(
    count: int,
    reference_digits: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gera exemplos sintéticos 28x28 de NÃO-NÚMEROS (rótulo 10):
    - Telas vazias ou com poucos pontos
    - Ruído aleatório / estática
    - Rabiscos (polilinhas aleatórias)
    - Formas geométricas (quadrados, grades, cruzes X, blocos cheios, carinhas)
    - Patches embaralhados de imagens reais do MNIST (mesma textura de traço, sem ser dígito)
    """
    rng = np.random.default_rng(seed)
    imgs = np.zeros((count, 28, 28), dtype=np.float32)

    for i in range(count):
        kind = i % 7
        img = imgs[i]

        if kind == 0:
            # Vazio ou alguns pontos isolados
            n_dots = int(rng.integers(0, 6))
            for _ in range(n_dots):
                y, x = int(rng.integers(2, 26)), int(rng.integers(2, 26))
                img[y : y + 2, x : x + 2] = float(rng.uniform(0.3, 1.0))

        elif kind == 1:
            # Ruído aleatório ou speckles
            if rng.random() < 0.5:
                img[:] = rng.uniform(0.0, 0.9, size=(28, 28)).astype(np.float32)
            else:
                mask = rng.random((28, 28)) < rng.uniform(0.08, 0.35)
                img[mask] = rng.uniform(0.4, 1.0, size=int(mask.sum())).astype(np.float32)

        elif kind == 2:
            # Rabiscos aleatórios (polilinha com 4 a 8 segmentos)
            n_pts = int(rng.integers(5, 9))
            pts = rng.uniform(3, 24, size=(n_pts, 2))
            thick = int(rng.integers(0, 2))
            for k in range(n_pts - 1):
                _draw_segment(
                    img, pts[k, 0], pts[k, 1], pts[k + 1, 0], pts[k + 1, 1], thickness=thick
                )

        elif kind == 3:
            # Quadrados, retângulos ou molduras
            x0, y0 = int(rng.integers(3, 12)), int(rng.integers(3, 12))
            x1, y1 = int(rng.integers(16, 25)), int(rng.integers(16, 25))
            if rng.random() < 0.45:
                img[y0:y1, x0:x1] = float(rng.uniform(0.6, 1.0))
            else:
                _draw_segment(img, x0, y0, x1, y0, 1)
                _draw_segment(img, x1, y0, x1, y1, 1)
                _draw_segment(img, x1, y1, x0, y1, 1)
                _draw_segment(img, x0, y1, x0, y0, 1)

        elif kind == 4:
            # Grades, listras ou X / estrela
            sub = int(rng.integers(0, 3))
            if sub == 0:
                step = int(rng.integers(4, 8))
                img[::step, :] = 0.85
                img[:, ::step] = 0.85
            elif sub == 1:
                _draw_segment(img, 4, 4, 23, 23, 1)
                _draw_segment(img, 23, 4, 4, 23, 1)
            else:
                # Carinha / 2 olhos + boca
                img[8:11, 8:11] = 0.95
                img[8:11, 17:20] = 0.95
                _draw_segment(img, 7, 18, 14, 22, 1)
                _draw_segment(img, 14, 22, 20, 18, 1)

        elif kind == 5:
            # Triângulo ou múltiplos traços desconexos
            if rng.random() < 0.5:
                _draw_segment(img, 14, 4, 4, 23, 1)
                _draw_segment(img, 4, 23, 23, 23, 1)
                _draw_segment(img, 23, 23, 14, 4, 1)
            else:
                for _ in range(int(rng.integers(3, 6))):
                    p = rng.uniform(2, 25, size=4)
                    _draw_segment(img, p[0], p[1], p[2], p[3], 0)

        else:
            # Patches 7x7 embaralhados de imagens reais do MNIST (excelente negativo difícil!)
            if reference_digits is not None and len(reference_digits) > 0:
                src = reference_digits[int(rng.integers(0, len(reference_digits)))].reshape(28, 28)
                blocks = [
                    src[r : r + 7, c : c + 7]
                    for r in range(0, 28, 7)
                    for c in range(0, 28, 7)
                ]
                perm = rng.permutation(16)
                for idx_b, p_idx in enumerate(perm):
                    r = (idx_b // 4) * 7
                    c = (idx_b % 4) * 7
                    img[r : r + 7, c : c + 7] = blocks[int(p_idx)]
                if rng.random() < 0.4:
                    img[:] = np.rot90(img, k=int(rng.integers(1, 4)))
            else:
                img[:] = rng.uniform(0.0, 0.8, size=(28, 28)).astype(np.float32)

    x_ood = imgs.reshape(count, 784)
    y_ood = np.full(count, 10, dtype=np.uint8)
    return x_ood, y_ood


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
    Rede Neural MLP configurável (ex: [784, 16, 16, 11] ou [784, 24, 18, 10]).
    Usa Softmax + Cross-Entropy na saída e ReLU ou Sigmoid nas camadas ocultas.
    Quando detect_non_digit=True, a saída possui 11 neurônios (0-9 + ∅ Não-Número).
    """

    def __init__(
        self,
        hidden_layers: list[int] | None = None,
        activation: str = "relu",
        detect_non_digit: bool = True,
        seed: int | None = None,
    ) -> None:
        if hidden_layers is None:
            hidden_layers = [16, 16]
        self.hidden_layers = [int(h) for h in hidden_layers]
        self.detect_non_digit = bool(detect_non_digit)
        self.output_size = 11 if self.detect_non_digit else 10
        self.layer_sizes = [784, *self.hidden_layers, self.output_size]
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
        self,
        pixels_784: np.ndarray,
        auto_center: bool = True,
        confidence_threshold: float = 0.60,
    ) -> dict[str, Any]:
        vec = np.clip(np.asarray(pixels_784, dtype=np.float32).reshape(784), 0.0, 1.0)
        ink = float(np.sum(vec))
        processed = center_digit_28x28(vec) if auto_center else vec
        activations, _ = self.forward(processed.reshape(1, 784))
        probs = activations[-1][0]
        raw_pred = int(np.argmax(probs))
        conf = float(probs[raw_pred])

        # Entropia normalizada (0 = certeza absoluta, 1 = dúvida máxima)
        p_safe = np.clip(probs, 1e-9, 1.0)
        entropy = float(-np.sum(p_safe * np.log(p_safe)) / np.log(len(probs)))

        non_digit_prob = float(probs[10]) if self.detect_non_digit else 0.0

        if ink < 1.5:
            is_digit = False
            reason = "empty"
            prediction: int | None = None
        elif self.detect_non_digit and raw_pred == 10:
            is_digit = False
            reason = "non_digit_class"
            prediction = None
        elif conf < confidence_threshold:
            is_digit = False
            reason = "low_confidence"
            prediction = None
        else:
            is_digit = True
            reason = "digit"
            prediction = raw_pred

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
            "is_digit": is_digit,
            "reason": reason,
            "prediction": prediction,
            "raw_prediction": raw_pred,
            "confidence": round(conf, 6),
            "non_digit_prob": round(non_digit_prob, 6),
            "entropy": round(entropy, 4),
            "probabilities": [round(float(p), 6) for p in probs.tolist()],
            "hidden_activations": hidden_vis,
            "processed_input": [round(float(v), 3) for v in processed.tolist()],
            "layer_sizes": self.layer_sizes,
            "detect_non_digit": self.detect_non_digit,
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
            "detect_non_digit": self.detect_non_digit,
            "total_parameters": self.total_parameters(),
            "trained_epochs": self.trained_epochs,
            "history": self.history,
        }
