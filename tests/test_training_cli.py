import sys

import torch

from advanced_ai.cli.train import main


def test_training_from_corpus_creates_tokenizer_and_final_checkpoint(
    tmp_path, monkeypatch
) -> None:
    train_file = tmp_path / "train.txt"
    train_file.write_text(
        "Merhaba dünya. Bu Türkçe bir eğitim metnidir. "
        "Dil modelleri metinlerden öğrenir. " * 8,
        encoding="utf-8",
    )
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        f"""
model:
  vocab_size: 64
  block_size: 8
  n_layer: 1
  n_head: 2
  n_embd: 16
  intermediate_size: 32
training:
  seed: 7
  batch_size: 2
  max_steps: 1
  eval_every: 10
  save_every: 10
  log_every: 1
  mixed_precision: none
  output_dir: {tmp_path / "artifacts"}
data:
  train_file: {train_file}
  eval_file: {tmp_path / "missing-valid.txt"}
  tokenizer_file: {tmp_path / "artifacts/tokenizer.json"}
  block_size: 8
  num_workers: 0
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["ans-train", "--config", str(config_file)])

    main()

    checkpoint_path = tmp_path / "artifacts/checkpoints/final.pt"
    assert (tmp_path / "artifacts/tokenizer.json").is_file()
    assert checkpoint_path.is_file()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["step"] == 1
    assert checkpoint["extra"]["model_config"]["block_size"] == 8
