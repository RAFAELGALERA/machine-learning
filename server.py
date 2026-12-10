"""
Servidor local do Armilar ML Lab.
Serve o Hub HTML (index.html), os projetos de estudo e a API Python/NumPy
para treinar, testar e avaliar redes neurais de verdade.

Uso:
    python server.py
    python server.py --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "01-mnist-3b1b"))

from mnist_net import (  # noqa: E402
    NeuralNetwork,
    download_mnist,
    is_mnist_downloaded,
    load_mnist,
)


class MnistLabState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.model = NeuralNetwork(hidden_layers=[16, 16], activation="relu")
        self.dataset: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.status = "idle"  # idle | downloading | training | error
        self.message = "Pronto. Configure a arquitetura e inicie o treino."
        self.target_epochs = 0
        self.current_run_epoch = 0
        self.stop_requested = False
        self.last_test_result: dict[str, Any] | None = None
        self.logs: list[str] = ["Sistema Armilar ML Lab inicializado (NumPy)."]

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {msg}")
        if len(self.logs) > 80:
            self.logs = self.logs[-80:]
        self.message = msg

    def ensure_dataset(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.dataset is not None:
            return self.dataset
        with self.lock:
            self.status = "downloading"
            self._log("Verificando/baixando dataset público MNIST (70.000 imagens 28x28)...")
        download_mnist(progress_cb=lambda m: self._log_threadsafe(m))
        data = load_mnist()
        with self.lock:
            self.dataset = data
            self._log(
                f"MNIST carregado: {len(data[0]):,} treino + {len(data[2]):,} teste."
            )
        return data

    def _log_threadsafe(self, msg: str) -> None:
        with self.lock:
            self._log(msg)

    def get_status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "status": self.status,
                "message": self.message,
                "dataset_downloaded": is_mnist_downloaded(),
                "dataset_loaded": self.dataset is not None,
                "current_run_epoch": self.current_run_epoch,
                "target_epochs": self.target_epochs,
                "model": self.model.summary(),
                "last_test": self.last_test_result,
                "logs": self.logs[-25:],
            }

    def configure(self, hidden_layers: list[int], activation: str) -> dict[str, Any]:
        clean_layers = _validate_hidden_layers(hidden_layers)
        with self.lock:
            if self.status in ("training", "downloading"):
                raise RuntimeError("Aguarde o processo atual terminar ou clique em Parar.")
            self.model = NeuralNetwork(hidden_layers=clean_layers, activation=activation)
            self.last_test_result = None
            self.current_run_epoch = 0
            self.target_epochs = 0
            self.status = "idle"
            arch_str = " → ".join(str(x) for x in self.model.layer_sizes)
            self._log(
                f"Rede reiniciada: {arch_str} ({self.model.activation.upper()}, "
                f"{self.model.total_parameters():,} parâmetros)."
            )
            return self.model.summary()

    def start_training(
        self,
        hidden_layers: list[int],
        activation: str,
        epochs: int,
        learning_rate: float,
        batch_size: int,
        reset: bool,
    ) -> None:
        clean_layers = _validate_hidden_layers(hidden_layers)
        epochs = max(1, min(50, int(epochs)))
        learning_rate = max(0.0005, min(2.0, float(learning_rate)))
        batch_size = max(8, min(512, int(batch_size)))

        with self.lock:
            if self.status in ("training", "downloading"):
                raise RuntimeError("Já existe um treinamento em andamento.")
            needs_reset = (
                reset
                or self.model.hidden_layers != clean_layers
                or self.model.activation != activation
            )
            if needs_reset:
                self.model = NeuralNetwork(
                    hidden_layers=clean_layers, activation=activation
                )
                self.last_test_result = None
            self.status = "training"
            self.stop_requested = False
            self.current_run_epoch = 0
            self.target_epochs = epochs
            arch_str = " → ".join(str(x) for x in self.model.layer_sizes)
            self._log(
                f"Iniciando treino: {arch_str} | {epochs} épocas | lr={learning_rate} | "
                f"batch={batch_size} | {activation.upper()}"
            )

        thread = threading.Thread(
            target=self._train_worker,
            args=(epochs, learning_rate, batch_size),
            daemon=True,
        )
        thread.start()

    def _train_worker(
        self, epochs: int, learning_rate: float, batch_size: int
    ) -> None:
        try:
            x_train, y_train, x_test, y_test = self.ensure_dataset()
            with self.lock:
                self.status = "training"

            for ep in range(1, epochs + 1):
                with self.lock:
                    if self.stop_requested:
                        self._log("Treinamento interrompido pelo usuário.")
                        self.status = "idle"
                        return
                    self.current_run_epoch = ep

                t0 = time.perf_counter()
                train_loss = self.model.train_epoch(
                    x_train, y_train, learning_rate=learning_rate, batch_size=batch_size
                )
                test_loss, test_acc = self.model.evaluate(x_test, y_test)
                elapsed = time.perf_counter() - t0

                entry = {
                    "epoch": self.model.trained_epochs,
                    "train_loss": round(train_loss, 4),
                    "test_loss": round(test_loss, 4),
                    "test_acc": round(test_acc * 100.0, 2),
                    "seconds": round(elapsed, 2),
                }
                with self.lock:
                    self.model.history.append(entry)
                    self._log(
                        f"Época {entry['epoch']} concluída em {entry['seconds']}s — "
                        f"Loss: {entry['train_loss']:.4f} | Acurácia Teste: {entry['test_acc']:.2f}%"
                    )

            with self.lock:
                self.status = "idle"
                last_acc = (
                    self.model.history[-1]["test_acc"] if self.model.history else 0.0
                )
                self._log(
                    f"Treino finalizado! Acurácia no conjunto de teste: {last_acc:.2f}%."
                )
        except Exception as exc:
            traceback.print_exc()
            with self.lock:
                self.status = "error"
                self._log(f"Erro no treinamento: {exc}")

    def request_stop(self) -> None:
        with self.lock:
            if self.status == "training":
                self.stop_requested = True
                self._log("Parada solicitada — encerrando ao fim da época atual...")

    def run_test_suite(self, sample_count: int = 12) -> dict[str, Any]:
        x_train, y_train, x_test, y_test = self.ensure_dataset()
        with self.lock:
            self.status = "idle" if self.status == "downloading" else self.status
            loss, acc = self.model.evaluate(x_test, y_test)
            rng = np.random.default_rng()
            idxs = rng.choice(len(x_test), size=min(sample_count, len(x_test)), replace=False)
            samples = []
            for idx in idxs:
                res = self.model.predict_single(x_test[idx], auto_center=False)
                samples.append(
                    {
                        "index": int(idx),
                        "label": int(y_test[idx]),
                        "prediction": res["prediction"],
                        "confidence": res["confidence"],
                        "correct": int(y_test[idx]) == res["prediction"],
                        "pixels": [round(float(v), 3) for v in x_test[idx].tolist()],
                    }
                )
            result = {
                "test_size": int(len(x_test)),
                "test_loss": round(loss, 4),
                "test_acc": round(acc * 100.0, 2),
                "samples": samples,
            }
            self.last_test_result = {
                "test_size": result["test_size"],
                "test_loss": result["test_loss"],
                "test_acc": result["test_acc"],
            }
            self._log(
                f"Avaliação oficial (10.000 imagens): {result['test_acc']:.2f}% de acerto "
                f"(loss={result['test_loss']:.4f})."
            )
            return result

    def predict(self, pixels: list[float], auto_center: bool = True) -> dict[str, Any]:
        if len(pixels) != 784:
            raise ValueError(f"Esperados 784 pixels (28x28), recebidos {len(pixels)}.")
        with self.lock:
            return self.model.predict_single(
                np.asarray(pixels, dtype=np.float32), auto_center=auto_center
            )


def _validate_hidden_layers(hidden_layers: Any) -> list[int]:
    if not isinstance(hidden_layers, list) or len(hidden_layers) == 0:
        raise ValueError("Informe ao menos 1 camada oculta (ex: [16, 16]).")
    if len(hidden_layers) > 6:
        raise ValueError("Máximo de 6 camadas ocultas suportadas.")
    result: list[int] = []
    for h in hidden_layers:
        val = int(h)
        if val < 2 or val > 512:
            raise ValueError("Cada camada oculta deve ter entre 2 e 512 neurônios.")
        result.append(val)
    return result


STATE = MnistLabState()


class ArmilarHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Mantém o console limpo (omite logs repetitivos de polling)
        if args and isinstance(args[0], str) and "/api/mnist/status" in args[0]:
            return
        super().log_message(format, *args)

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._send_json({"ok": True, "engine": "python-numpy"})
            return
        if self.path == "/api/mnist/status":
            self._send_json(STATE.get_status())
            return
        super().do_GET()

    def do_POST(self) -> None:
        try:
            body = self._read_json()

            if self.path == "/api/mnist/dataset":
                threading.Thread(target=self._download_bg, daemon=True).start()
                self._send_json({"ok": True, "message": "Download iniciado."})
                return

            if self.path == "/api/mnist/configure":
                summary = STATE.configure(
                    hidden_layers=body.get("hidden_layers", [16, 16]),
                    activation=body.get("activation", "relu"),
                )
                self._send_json({"ok": True, "model": summary})
                return

            if self.path == "/api/mnist/train":
                STATE.start_training(
                    hidden_layers=body.get("hidden_layers", [16, 16]),
                    activation=body.get("activation", "relu"),
                    epochs=body.get("epochs", 6),
                    learning_rate=body.get("learning_rate", 0.15),
                    batch_size=body.get("batch_size", 64),
                    reset=bool(body.get("reset", False)),
                )
                self._send_json({"ok": True})
                return

            if self.path == "/api/mnist/stop":
                STATE.request_stop()
                self._send_json({"ok": True})
                return

            if self.path == "/api/mnist/test":
                count = int(body.get("sample_count", 12))
                res = STATE.run_test_suite(sample_count=count)
                self._send_json({"ok": True, **res})
                return

            if self.path == "/api/mnist/predict":
                res = STATE.predict(
                    pixels=body.get("pixels", []),
                    auto_center=bool(body.get("auto_center", True)),
                )
                self._send_json({"ok": True, **res})
                return

            self._send_json({"ok": False, "error": "Endpoint não encontrado."}, status=404)
        except Exception as exc:
            self._send_json(
                {"ok": False, "error": str(exc)},
                status=HTTPStatus.BAD_REQUEST,
            )

    @staticmethod
    def _download_bg() -> None:
        try:
            STATE.ensure_dataset()
            with STATE.lock:
                if STATE.status == "downloading":
                    STATE.status = "idle"
        except Exception as exc:
            with STATE.lock:
                STATE.status = "error"
                STATE._log(f"Erro ao baixar MNIST: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor Armilar ML Lab")
    parser.add_argument("--host", default="127.0.0.1", help="Host de escuta")
    parser.add_argument("--port", type=int, default=8000, help="Porta HTTP")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ArmilarHandler)
    print(f"\n  ✦ Armilar ML Lab rodando em: http://{args.host}:{args.port}")
    print(f"  ✦ Hub principal:            http://{args.host}:{args.port}/index.html")
    print(f"  ✦ Estúdio MNIST (3b1b):     http://{args.host}:{args.port}/01-mnist-3b1b/index.html")
    print("  ✦ Pressione Ctrl+C para encerrar.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor encerrado.")
        server.server_close()


if __name__ == "__main__":
    main()
