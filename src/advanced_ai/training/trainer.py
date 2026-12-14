"""Distributed-ready training loop."""

import math
import random
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from rich.console import Console
from rich.table import Table
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from ..config import ExperimentConfig
from ..model.transformer import TransformerLanguageModel
from .checkpoint import CheckpointManager
from .scheduler import LearningRateScheduler


class Trainer:
    def __init__(
        self,
        model: TransformerLanguageModel,
        train_loader: DataLoader,
        eval_loader: Optional[DataLoader],
        config: ExperimentConfig,
        console: Optional[Console] = None,
    ) -> None:
        self.config = config
        self.console = console or Console()
        self.device = self._select_device()
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.output_dir = Path(config.training.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint = CheckpointManager(
            self.output_dir / "checkpoints",
            keep_last=3,
        )
        self.optimizer = self._build_optimizer()
        self.scheduler = LearningRateScheduler(
            self.optimizer,
            warmup_steps=config.scheduler.warmup_steps,
            max_steps=config.training.max_steps,
            min_lr_ratio=config.scheduler.min_lr_ratio,
            name=config.scheduler.name,
        )
        self.scaler = self._build_scaler()
        self.step = 0
        self.is_best = False
        self.train_iter = iter(train_loader)
        self.autocast_dtype = self._autocast_dtype()

    def _select_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _autocast_dtype(self) -> Optional[torch.dtype]:
        if self.device.type != "cuda":
            return None
        name = self.config.training.mixed_precision.lower()
        if name == "bf16":
            return torch.bfloat16
        if name == "fp16":
            return torch.float16
        return None

    def _build_scaler(self) -> Optional[torch.cuda.amp.GradScaler]:
        if (
            self.device.type == "cuda"
            and self.config.training.mixed_precision.lower() == "fp16"
        ):
            return torch.cuda.amp.GradScaler()
        return None

    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay = []
        no_decay = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim < 2 or name.endswith("bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        parameter_groups = [
            {
                "params": decay,
                "weight_decay": self.config.optimizer.weight_decay,
            },
            {
                "params": no_decay,
                "weight_decay": 0.0,
            },
        ]
        optimizer_name = self.config.optimizer.name.lower()
        if optimizer_name == "adamw":
            return torch.optim.AdamW(
                parameter_groups,
                lr=self.config.optimizer.learning_rate,
                betas=(self.config.optimizer.beta1, self.config.optimizer.beta2),
                eps=self.config.optimizer.eps,
                fused=self.device.type == "cuda" and self.config.optimizer.fused,
            )
        if optimizer_name == "lion":
            try:
                from lion_pytorch import Lion

                return Lion(parameter_groups, lr=self.config.optimizer.learning_rate)
            except ImportError as exc:
                raise ImportError("Lion requires the optional package lion-pytorch") from exc
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    @staticmethod
    def set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train(self) -> None:
        self.set_seed(self.config.training.seed)
        if self.config.training.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)
        if self.config.training.grad_checkpointing:
            for layer in self.model.layers:
                layer.requires_grad_(True)

        accumulation = self.config.training.gradient_accumulation_steps
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        started = time.time()
        running_loss = 0.0

        while self.step < self.config.training.max_steps:
            batch_loss = 0.0
            for _ in range(accumulation):
                batch = self._next_batch()
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.autocast_dtype,
                    enabled=self.autocast_dtype is not None,
                ):
                    output = self.model(input_ids=input_ids, labels=labels)
                    loss = output["loss"] / accumulation

                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                batch_loss += loss.detach().float().item()

            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm,
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.max_grad_norm,
                )
                self.optimizer.step()

            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1
            running_loss += batch_loss

            if self.step % self.config.training.log_every == 0:
                avg_loss = running_loss / self.config.training.log_every
                elapsed = time.time() - started
                tokens = (
                    self.config.training.batch_size
                    * accumulation
                    * self.config.training.log_every
                    * self.config.model.block_size
                )
                throughput = tokens / max(elapsed, 1e-9)
                lr = self.scheduler.get_last_lr()[0]
                self.console.print(
                    f"[cyan]step={self.step}[/cyan] "
                    f"loss={avg_loss:.4f} ppl={math.exp(min(avg_loss, 20)):,.2f} "
                    f"lr={lr:.2e} grad_norm={float(grad_norm):.2f} "
                    f"tok/s={throughput:,.0f}",
                )
                running_loss = 0.0
                started = time.time()

            if self.eval_loader is not None and self.step % self.config.training.eval_every == 0:
                eval_loss = self.evaluate()
                self.is_best = self.checkpoint.best_score is None or eval_loss < self.checkpoint.best_score
                self.checkpoint.save(
                    name=f"step_{self.step}",
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    step=self.step,
                    score=eval_loss,
                    extra={"model_config": self.model.config.__dict__},
                )
            elif self.step % self.config.training.save_every == 0:
                self.checkpoint.save(
                    name=f"step_{self.step}",
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    step=self.step,
                    extra={"model_config": self.model.config.__dict__},
                )

        self.checkpoint.save(
            name="final",
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=self.step,
            extra={"model_config": self.model.config.__dict__},
        )
        self.console.print("[bold green]Training complete[/bold green]")

    def _next_batch(self) -> dict[str, torch.Tensor]:
        try:
            return next(self.train_iter)
        except StopIteration:
            self.train_iter = iter(self.train_loader)
            return next(self.train_iter)

    @torch.no_grad()
    def evaluate(self) -> float:
        if self.eval_loader is None:
            raise ValueError("eval_loader is required")
        self.model.eval()
        losses = []
        for index, batch in enumerate(self.eval_loader):
            if index >= self.config.training.eval_batches:
                break
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.autocast_dtype,
                enabled=self.autocast_dtype is not None,
            ):
                loss = self.model(input_ids=input_ids, labels=labels)["loss"]
            losses.append(loss.float().item())
        eval_loss = float(np.mean(losses)) if losses else float("inf")
        self.model.train()
        table = Table(title="Evaluation")
        table.add_row("step", str(self.step))
        table.add_row("loss", f"{eval_loss:.4f}")
        table.add_row("perplexity", f"{math.exp(min(eval_loss, 20)):,.2f}")
        self.console.print(table)
        return eval_loss
