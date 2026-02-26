from __future__ import annotations

import argparse
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)

from .metrics import significance_test_one_news, winner_accuracy_from_long_df
from .utils import ensure_dir, set_global_seed


@dataclass
class Standardizer:
    mean: float
    std: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean


def _load_train_test_csvs(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    # Prefer the "code_dataset" files (match authors)
    train_path = data_dir / "code_dataset" / "LoRA_CTR_train.csv"
    test_path = data_dir / "code_dataset" / "LoRA_CTR_test.csv"
    if not train_path.exists():
        train_path = data_dir / "train.csv"
    if not test_path.exists():
        test_path = data_dir / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Cannot find train/test CSVs under {data_dir}. "
            "Expected either code_dataset/LoRA_CTR_train.csv and code_dataset/LoRA_CTR_test.csv "
            "or train.csv and test.csv."
        )
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def build_dataset_dict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[DatasetDict, Standardizer, list[int]]:
    # Keep required columns; drop NA
    keep_cols = ["test_id", "headline", "CTR", "impressions", "clicks"]
    train_df = train_df[keep_cols].dropna().copy()
    test_df = test_df[keep_cols].dropna().copy()

    # Standardize labels by train mean/std (match authors' utils.py)
    mean = float(train_df["CTR"].mean())
    std = float(train_df["CTR"].std())
    if std <= 0:
        raise ValueError("Train CTR std is non-positive; cannot standardize.")
    scaler = Standardizer(mean=mean, std=std)

    train_df["labels"] = (train_df["CTR"] - mean) / std
    test_df["labels"] = (test_df["CTR"] - mean) / std

    # Identify significant test_ids (match authors' common/utils.py)
    significant_test_ids: list[int] = []
    for tid, g in test_df.groupby("test_id"):
        impressions = g["impressions"].to_list()
        clicks = g["clicks"].to_list()
        ctrs = g["CTR"].to_list()
        if significance_test_one_news(impressions, clicks, ctrs):
            significant_test_ids.append(int(tid))

    data = DatasetDict(
        {
            "train": Dataset.from_pandas(train_df, preserve_index=False),
            "test": Dataset.from_pandas(test_df, preserve_index=False),
        }
    )
    return data, scaler, significant_test_ids


def tokenize_dataset(
    data: DatasetDict,
    tokenizer,
) -> DatasetDict:
    def preprocess_function(examples):
        return tokenizer(examples["headline"], truncation=True)

    tokenized = data.map(preprocess_function, batched=True)
    return tokenized


def evaluate_winner_accuracy(
    tokenized_split: Dataset,
    preds_std: np.ndarray,
    scaler: Standardizer,
    subset_test_ids: Optional[set[int]] = None,
) -> float:
    # tokenized_split includes columns: test_id, CTR, ...
    df = pd.DataFrame(
        {
            "test_id": tokenized_split["test_id"],
            "real_CTR": tokenized_split["CTR"],
            "pred_CTR": scaler.inverse(preds_std),
        }
    )
    if subset_test_ids is not None:
        df = df[df["test_id"].isin(subset_test_ids)].copy()
    return winner_accuracy_from_long_df(df, true_col="real_CTR", pred_col="pred_CTR")


def mse(preds: np.ndarray, labels: np.ndarray) -> float:
    preds = np.asarray(preds, dtype=float)
    labels = np.asarray(labels, dtype=float)
    return float(np.mean((preds - labels) ** 2))


class EpochEndEvalCallback(TrainerCallback):
    def __init__(
        self,
        trainer: Trainer,
        tokenized_train: Dataset,
        tokenized_test: Dataset,
        scaler: Standardizer,
        significant_test_ids: list[int],
        log_store: dict,
    ):
        self.trainer = trainer
        self.tokenized_train = tokenized_train
        self.tokenized_test = tokenized_test
        self.scaler = scaler
        self.significant_test_ids = set(significant_test_ids)
        self.log_store = log_store

    def _eval_split(self, split: Dataset) -> tuple[float, float, float]:
        # Returns: mse, acc_all, acc_sig
        out = self.trainer.predict(split)
        preds_std = out.predictions.squeeze(-1)
        labels = np.asarray(split["labels"], dtype=float)
        loss = mse(preds_std, labels)
        acc_all = evaluate_winner_accuracy(split, preds_std, self.scaler, subset_test_ids=None)
        acc_sig = evaluate_winner_accuracy(split, preds_std, self.scaler, subset_test_ids=self.significant_test_ids)
        return loss, acc_all, acc_sig

    def on_train_begin(self, args, state, control, **kwargs):
        # epoch 0 evaluation (before training) to mirror Figure 4
        train_loss, train_acc_all, _ = self._eval_split(self.tokenized_train)
        test_loss, test_acc_all, test_acc_sig = self._eval_split(self.tokenized_test)

        self.log_store["epoch_rec"].append(0)
        self.log_store["global_step_rec"].append(0)
        self.log_store["train_loss_rec"].append(train_loss)
        self.log_store["test_loss_rec"].append(test_loss)
        self.log_store["train_accuracy_rec"].append(train_acc_all)
        self.log_store["test_accuracy_rec_all"].append(test_acc_all)
        self.log_store["test_accuracy_rec_significant"].append(test_acc_sig)

    def on_epoch_end(self, args, state, control, **kwargs):
        # Evaluate at end of each epoch
        epoch = int(round(state.epoch)) if state.epoch is not None else len(self.log_store["epoch_rec"])
        train_loss, train_acc_all, _ = self._eval_split(self.tokenized_train)
        test_loss, test_acc_all, test_acc_sig = self._eval_split(self.tokenized_test)

        self.log_store["epoch_rec"].append(epoch)
        self.log_store["global_step_rec"].append(int(state.global_step))
        self.log_store["train_loss_rec"].append(train_loss)
        self.log_store["test_loss_rec"].append(test_loss)
        self.log_store["train_accuracy_rec"].append(train_acc_all)
        self.log_store["test_accuracy_rec_all"].append(test_acc_all)
        self.log_store["test_accuracy_rec_significant"].append(test_acc_sig)


def finetune_llama3_lora(
    model_path: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
    epochs: int = 10,
    lr: float = 2e-5,
    train_batch_size: int = 16,
    eval_batch_size: int = 16,
    weight_decay: float = 0.05,
    grad_accum_steps: int = 1,
    seed: int = 42,
    fp16: bool = True,
    use_4bit: bool = False,
) -> dict:
    """
    Fine-tune Llama-3-8B with LoRA to predict CTR (regression) and log Figure-4-style curves.

    Returns:
        log_store dict (also saved to output_dir/logs/train_log.pkl)
    """
    set_global_seed(seed)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    ensure_dir(output_dir / "logs")
    ensure_dir(output_dir / "model")

    train_df, test_df = _load_train_test_csvs(data_dir)
    data, scaler, significant_test_ids = build_dataset_dict(train_df, test_df)

    # Tokenizer (offline)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token

    tokenized = tokenize_dataset(data, tokenizer)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Model (offline)
    quantization_config = None
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig

            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        except Exception as e:
            raise RuntimeError("use_4bit=True requires bitsandbytes + BitsAndBytesConfig.") from e

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        num_labels=1,
        local_files_only=True,
        torch_dtype=torch.float16 if fp16 else None,
        quantization_config=quantization_config,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.pad_token_id = model.config.eos_token_id

    # LoRA config (match authors' settings in repo)
    lora_config = LoraConfig(
        r=4,
        lora_alpha=4,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.3,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=str(output_dir / "model"),
        learning_rate=lr,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        fp16=fp16,
        evaluation_strategy="no",  # we do our own logging
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=False,
        logging_strategy="epoch",
        report_to="none",
        remove_unused_columns=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    log_store = {
        "train_loss_rec": [],
        "test_loss_rec": [],
        "train_accuracy_rec": [],
        "test_accuracy_rec_all": [],
        "test_accuracy_rec_significant": [],
        "epoch_rec": [],
        "global_step_rec": [],
        "scaler": {"mean": scaler.mean, "std": scaler.std},
        "significant_test_ids": significant_test_ids,
    }

    callback = EpochEndEvalCallback(
        trainer=trainer,
        tokenized_train=tokenized["train"],
        tokenized_test=tokenized["test"],
        scaler=scaler,
        significant_test_ids=significant_test_ids,
        log_store=log_store,
    )
    trainer.add_callback(callback)

    trainer.train()

    # Save adapter + tokenizer
    model.save_pretrained(str(output_dir / "model"))
    tokenizer.save_pretrained(str(output_dir / "model"))

    # Save log
    with open(output_dir / "logs" / "train_log.pkl", "wb") as f:
        pickle.dump(log_store, f)

    # Save predictions on test set
    pred_out = trainer.predict(tokenized["test"])
    preds_std = pred_out.predictions.squeeze(-1)
    preds_ctr = scaler.inverse(preds_std)

    pred_df = test_df.copy()
    pred_df = pred_df.sort_values(["test_id"]).reset_index(drop=True)
    pred_df["pred_CTR"] = preds_ctr
    pred_df.rename(columns={"CTR": "real_CTR"}, inplace=True)

    pred_df.to_csv(output_dir / "predictions_test.csv", index=False)

    return log_store


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True, help="Local path to Meta-Llama-3-8B")
    p.add_argument("--data_dir", type=str, required=True, help="Directory containing processed train/test CSVs")
    p.add_argument("--output_dir", type=str, required=True, help="Output directory for logs and model")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--train_batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_fp16", action="store_true")
    p.add_argument("--use_4bit", action="store_true")
    return p


def main():
    args = build_argparser().parse_args()
    finetune_llama3_lora(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        weight_decay=args.weight_decay,
        grad_accum_steps=args.grad_accum_steps,
        seed=args.seed,
        fp16=not args.no_fp16,
        use_4bit=args.use_4bit,
    )


if __name__ == "__main__":
    main()
