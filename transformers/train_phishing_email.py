from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    set_seed,
)


MODEL_NAME = "distilbert/distilbert-base-uncased"
LABEL2ID = {"Safe Email": 0, "Phishing Email": 1}
ID2LABEL = {value: key for key, value in LABEL2ID.items()}
SEED = 42
DEFAULT_MAX_LENGTH = 256
DEFAULT_MAX_CHARS = 8192
SCRIPT_DIR = Path(__file__).resolve().parent


def load_and_clean_data(data_path: Path, max_chars: int) -> pd.DataFrame:
    required_columns = ["Email Text", "Email Type"]
    df = pd.read_csv(data_path, usecols=required_columns)

    if df["Email Type"].isna().any():
        raise ValueError("The dataset contains rows without an Email Type label.")

    unknown_labels = sorted(set(df["Email Type"]) - set(LABEL2ID))
    if unknown_labels:
        raise ValueError(f"Unexpected Email Type labels: {unknown_labels}")

    df = df.dropna(subset=["Email Text"]).copy()
    df["text"] = (
        df["Email Text"].astype("string").str.strip().str.slice(0, max_chars)
    )
    df = df.loc[df["text"].notna() & df["text"].ne("")].copy()
    df["label"] = df["Email Type"].map(LABEL2ID).astype("int64")

    label_counts = df.groupby("text", sort=False)["label"].nunique()
    conflicting_texts = label_counts[label_counts > 1].index
    conflicting_rows = int(df["text"].isin(conflicting_texts).sum())
    if conflicting_rows:
        print(
            f"Removing {conflicting_rows} rows whose identical model input "
            "has conflicting labels."
        )
        df = df.loc[~df["text"].isin(conflicting_texts)].copy()

    before_deduplication = len(df)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"Removed {before_deduplication - len(df)} repeated email rows.")
    print(f"Usable unique emails: {len(df):,}")
    print("Class counts:")
    print(df["Email Type"].value_counts().to_string())
    return df[["text", "label"]]


def split_data(
    df: pd.DataFrame, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val_df, test_df = train_test_split(
        df,
        test_size=0.1,
        random_state=seed,
        stratify=df["label"],
    )
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=1 / 9,
        random_state=seed,
        stratify=train_val_df["label"],
    )
    print(
        f"Split sizes — train: {len(train_df):,}, "
        f"validation: {len(val_df):,}, test: {len(test_df):,}"
    )
    return train_df, val_df, test_df


class EmailDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self.encodings = tokenizer(
            frame["text"].tolist(),
            truncation=True,
            max_length=max_length,
        )
        self.labels = frame["label"].tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    logits = eval_pred.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predictions = np.argmax(logits, axis=-1)
    labels = eval_pred.label_ids
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
        "phishing_precision": float(
            precision_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "phishing_recall": float(
            recall_score(labels, predictions, pos_label=1, zero_division=0)
        ),
        "phishing_f1": float(
            f1_score(labels, predictions, pos_label=1, zero_division=0)
        ),
    }


def smoke_test(
    model: torch.nn.Module,
    dataset: EmailDataset,
    collator: DataCollatorWithPadding,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    examples = [dataset[0], dataset[min(1, len(dataset) - 1)]]
    batch = collator(examples)
    batch = {key: value.to(device) for key, value in batch.items()}

    with torch.no_grad():
        loss = model(**batch).loss

    if loss is None or not torch.isfinite(loss).item():
        raise RuntimeError("The model smoke test produced a non-finite loss.")
    print(f"Model smoke test passed; sample batch loss: {loss.item():.4f}")


def load_model() -> torch.nn.Module:
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="single_label_classification",
    )


def require_accelerate() -> None:
    if importlib.util.find_spec("accelerate") is None:
        raise RuntimeError(
            "Transformers Trainer requires accelerate. Install it in this "
            "environment with: python -m pip install accelerate"
        )


def create_training_arguments(args: argparse.Namespace, train_size: int) -> Any:
    from transformers import TrainingArguments

    micro_batches_per_epoch = math.ceil(train_size / args.train_batch_size)
    optimizer_steps_per_epoch = math.ceil(
        micro_batches_per_epoch / args.gradient_accumulation_steps
    )
    total_optimizer_steps = math.ceil(optimizer_steps_per_epoch * args.epochs)
    warmup_steps = math.ceil(total_optimizer_steps * 0.1)
    print(f"Warmup steps: {warmup_steps:,}")

    return TrainingArguments(
        output_dir=str(args.output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        logging_strategy="epoch",
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )


def train(args: argparse.Namespace) -> None:
    require_accelerate()
    from transformers import Trainer

    df = load_and_clean_data(args.data_path, args.max_chars)
    train_df, val_df, test_df = split_data(df)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_dataset = EmailDataset(train_df, tokenizer, args.max_length)
    val_dataset = EmailDataset(val_df, tokenizer, args.max_length)
    test_dataset = EmailDataset(test_df, tokenizer, args.max_length)
    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if torch.cuda.is_available() else None,
    )

    model = load_model()
    print(
        "The sequence-classification head is newly initialized; fine-tuning "
        "will train it for the Safe Email / Phishing Email labels."
    )
    smoke_test(model, train_dataset, collator)

    training_args = create_training_arguments(args, len(train_dataset))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    test_metrics = trainer.evaluate(
        eval_dataset=test_dataset,
        metric_key_prefix="test",
    )
    print("Held-out test metrics:")
    for metric, value in test_metrics.items():
        if isinstance(value, (int, float)):
            print(f"  {metric}: {value:.4f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    print(f"Saved fine-tuned model and tokenizer to: {args.output_dir}")

    from transformers import pipeline

    classifier = pipeline(
        "text-classification",
        model=trainer.model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1,
    )
    example_email = (
        "Your account will be suspended. Verify your password immediately "
        "using this link."
    )
    prediction = classifier(
        example_email[: args.max_chars],
        truncation=True,
        max_length=args.max_length,
    )[0]
    print(
        f"Example prediction: {prediction['label']} "
        f"(score={prediction['score']:.3f})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT to classify safe and phishing emails."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=SCRIPT_DIR / "Phishing_Email.csv",
        help="Path to the CSV dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "email_phishing_distilbert",
        help="Directory for checkpoints and the final model.",
    )
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Check data preparation and one model forward pass without training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(SEED)
    if not args.data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {args.data_path}")

    if args.smoke_test:
        df = load_and_clean_data(args.data_path, args.max_chars)
        train_df, _, _ = split_data(df)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        dataset = EmailDataset(train_df, tokenizer, args.max_length)
        collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            pad_to_multiple_of=8 if torch.cuda.is_available() else None,
        )
        model = load_model()
        smoke_test(model, dataset, collator)
        return

    train(args)


if __name__ == "__main__":
    main()
