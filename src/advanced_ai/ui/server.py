"""Loopback-only web UI and one-click local training for Hydra AI 1."""

import argparse
import json
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any

import torch

from ..config import ExperimentConfig, save_config
from ..data.tokenizer import BytePairTokenizer
from ..model.transformer import GPTConfig, TransformerLanguageModel
from .corpus import WikipediaCorpusBuilder


class ModelRunner:
    def __init__(self, checkpoint_path: Path, tokenizer_path: Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config_values = checkpoint.get("extra", {}).get("model_config")
        if not isinstance(config_values, dict):
            raise ValueError(f"Checkpoint has no model configuration: {checkpoint_path}")
        self.tokenizer = BytePairTokenizer.from_file(tokenizer_path)
        self.model = TransformerLanguageModel(GPTConfig(**config_values))
        self.model.load_state_dict(checkpoint["model"])
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def generate(self, prompt: str) -> str:
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not input_ids:
            raise ValueError("Enter a non-empty prompt")
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        generated = self.model.generate(
            input_tensor,
            max_new_tokens=80,
            temperature=0.8,
            top_k=40,
            top_p=0.95,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        new_ids = generated[0, len(input_ids) :].tolist()
        return self.tokenizer.decode(new_ids).strip()


class HydraApplication:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.expanduser().resolve()
        self.data_dir = self.workspace / "data"
        self.artifacts_dir = self.workspace / "artifacts"
        self.checkpoint_path = self.artifacts_dir / "checkpoints" / "final.pt"
        self.tokenizer_path = self.artifacts_dir / "tokenizer.json"
        self.config_path = self.artifacts_dir / "hydra_ai_1.yaml"
        self.log_path = self.artifacts_dir / "training.log"
        self._lock = threading.RLock()
        self._runner: ModelRunner | None = None
        self._status: dict[str, Any] = {
            "state": "starting",
            "message": "Preparing Hydra AI 1",
            "logs": [],
        }

    def load_existing_model(self) -> None:
        self._runner = ModelRunner(self.checkpoint_path, self.tokenizer_path)
        self._set_status("ready", "Model loaded")

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {**self._status, "logs": list(self._status["logs"])}

    def _set_status(self, state: str, message: str) -> None:
        with self._lock:
            self._status["state"] = state
            self._status["message"] = message

    def _append_log(self, line: str) -> None:
        entry = line.rstrip()
        with self._lock:
            logs = self._status["logs"]
            logs.append(entry)
            self._status["logs"] = logs[-20:]
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as log_file:
                log_file.write(f"{entry}\n")

    def start_training(self) -> bool:
        with self._lock:
            if self._status["state"] in {"downloading", "training"}:
                return False
            if self._status["state"] == "ready":
                return False
            self._status = {
                "state": "downloading",
                "message": "Preparing bilingual training data",
                "logs": self._status.get("logs", []),
            }
        threading.Thread(target=self._train, daemon=True).start()
        return True

    def _build_config(self) -> None:
        config = ExperimentConfig()
        config.model.vocab_size = 4000
        config.model.block_size = 128
        config.model.n_layer = 2
        config.model.n_head = 4
        config.model.n_embd = 128
        config.model.intermediate_size = 384
        config.training.batch_size = 4
        config.training.gradient_accumulation_steps = 2
        config.training.max_steps = 300
        config.training.eval_every = 100
        config.training.save_every = 100
        config.training.log_every = 10
        config.training.eval_batches = 10
        config.training.output_dir = str(self.artifacts_dir)
        config.training.mixed_precision = "none"
        config.data.train_file = str(self.data_dir / "train.txt")
        config.data.eval_file = str(self.data_dir / "valid.txt")
        config.data.tokenizer_file = str(self.tokenizer_path)
        config.data.block_size = 128
        config.data.num_workers = 0
        save_config(config, self.config_path)

    def _train(self) -> None:
        try:
            self.workspace.mkdir(parents=True, exist_ok=True)
            corpus = WikipediaCorpusBuilder(
                self.workspace,
                progress=self._corpus_progress,
            )
            corpus.ensure_corpus()
            self._build_config()
            self._set_status("training", "Training the model from scratch")
            command = [
                sys.executable,
                "-m",
                "advanced_ai.cli.train",
                "--config",
                str(self.config_path),
            ]
            with subprocess.Popen(
                command,
                cwd=self.workspace,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            ) as process:
                if process.stdout is None:
                    raise RuntimeError("Could not read the training process output")
                for line in process.stdout:
                    self._append_log(line)
                return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(
                    f"Training process exited with status {return_code}; see logs"
                )
            runner = ModelRunner(self.checkpoint_path, self.tokenizer_path)
            with self._lock:
                self._runner = runner
            self._set_status("ready", "Training complete")
        except Exception as exc:
            self._append_log(f"ERROR: {exc}")
            self._set_status("error", str(exc))

    def _corpus_progress(self, message: str) -> None:
        self._set_status("downloading", message)
        self._append_log(f"{message}\n")

    def generate(self, prompt: str) -> str:
        with self._lock:
            runner = self._runner
        if runner is None:
            raise RuntimeError("The model is not ready yet")
        return runner.generate(prompt)


def _handler(application: HydraApplication, port: int) -> type[BaseHTTPRequestHandler]:
    page = files("advanced_ai.ui").joinpath("index.html").read_text(encoding="utf-8")
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = {f"http://{host}" for host in allowed_hosts}

    class RequestHandler(BaseHTTPRequestHandler):
        def _is_local_request(self) -> bool:
            host = self.headers.get("Host", "").lower()
            origin = self.headers.get("Origin")
            return host in allowed_hosts and (
                origin is None or origin.lower() in allowed_origins
            )

        def _send(self, status_code: int, body: bytes, content_type: str) -> None:
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status_code, body, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if not self._is_local_request():
                self._send_json(403, {"error": "Local requests only"})
                return
            if self.path in {"/", "/index.html"}:
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._send_json(200, application.status())
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if not self._is_local_request():
                self._send_json(403, {"error": "Local requests only"})
                return
            if self.path == "/api/train":
                started = application.start_training()
                status_code = 202 if started else 409
                self._send_json(status_code, application.status())
                return
            if self.path != "/api/generate":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if content_length <= 0 or content_length > 16_384:
                    raise ValueError("Request body must be between 1 and 16384 bytes")
                payload = json.loads(self.rfile.read(content_length))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object")
                prompt = payload.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("Enter a non-empty prompt")
                generated = application.generate(prompt.strip())
                self._send_json(200, {"text": generated})
            except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})
            except RuntimeError as exc:
                self._send_json(503, {"error": str(exc)})

        def log_message(self, format_string: str, *args: Any) -> None:
            print(f"Hydra AI 1: {format_string % args}")

    return RequestHandler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Hydra AI 1 local web interface")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.home() / ".hydra-ai-1",
        help="Directory for downloaded corpus, tokenizer, and model checkpoints",
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 1 <= args.port <= 65535:
        raise ValueError("Port must be between 1 and 65535")
    application = HydraApplication(args.workspace)
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        _handler(application, args.port),
    )
    server.daemon_threads = True
    if application.checkpoint_path.is_file() and application.tokenizer_path.is_file():
        application.load_existing_model()
    else:
        application.start_training()

    address = f"http://127.0.0.1:{args.port}"
    print(f"Hydra AI 1 is available at {address}")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Hydra AI 1")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
