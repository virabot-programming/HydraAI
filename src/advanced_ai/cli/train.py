"""CLI entry point for model training."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config import ExperimentConfig, load_config
from ..data.dataset import TextDataset
from ..data.tokenizer import BytePairTokenizer
from ..model.transformer import GPTConfig, TransformerLanguageModel
from ..training.trainer import Trainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an advanced Transformer language model")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    return parser


def load_or_train_tokenizer(config: ExperimentConfig) -> BytePairTokenizer:
    tokenizer_path = Path(config.data.tokenizer_file)
    if tokenizer_path.is_file():
        return BytePairTokenizer.from_file(tokenizer_path)

    train_path = Path(config.data.train_file)
    if not train_path.is_file():
        raise FileNotFoundError(
            f"Training corpus not found: {train_path}. Add a UTF-8 corpus or configure "
            "data.train_file before training."
        )

    tokenizer = BytePairTokenizer.train(
        files=[train_path],
        output_path=tokenizer_path,
        vocab_size=config.model.vocab_size,
    )
    return tokenizer


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
    }


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    Trainer.set_seed(config.training.seed)
    tokenizer = load_or_train_tokenizer(config)

    if config.data.block_size > config.model.block_size:
        raise ValueError(
            "data.block_size cannot exceed model.block_size "
            f"({config.data.block_size} > {config.model.block_size})"
        )

    model_config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=config.model.block_size,
        n_layer=config.model.n_layer,
        n_head=config.model.n_head,
        n_kv_head=config.model.n_kv_head,
        n_embd=config.model.n_embd,
        intermediate_size=config.model.intermediate_size,
        dropout=config.model.dropout,
        residual_dropout=config.model.residual_dropout,
        attention_dropout=config.model.attention_dropout,
        embedding_dropout=config.model.embedding_dropout,
        tie_embeddings=config.model.tie_embeddings,
        rms_norm_eps=config.model.rms_norm_eps,
        rope_theta=config.model.rope_theta,
        activation=config.model.activation,
        use_flash_attention=config.model.use_flash_attention,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = TransformerLanguageModel(model_config)

    train_dataset = TextDataset(
        config.data.train_file,
        tokenizer,
        block_size=config.data.block_size,
        append_eos=config.data.append_eos,
    )
    eval_dataset = None
    eval_path = Path(config.data.eval_file)
    if eval_path.exists():
        eval_dataset = TextDataset(
            eval_path,
            tokenizer,
            block_size=config.data.block_size,
            append_eos=config.data.append_eos,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=True,
        collate_fn=collate,
        drop_last=False,
    )
    eval_loader = (
        DataLoader(
            eval_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            pin_memory=True,
            collate_fn=collate,
        )
        if eval_dataset is not None
        else None
    )

    trainer = Trainer(model, train_loader, eval_loader, config)
    if args.resume:
        trainer.checkpoint.load(
            args.resume,
            trainer.model,
            trainer.optimizer,
            trainer.scheduler,
            map_location=trainer.device,
        )
        trainer.step = torch.load(
            args.resume,
            map_location=trainer.device,
            weights_only=False,
        )["step"]
    trainer.train()


if __name__ == "__main__":
    main()
