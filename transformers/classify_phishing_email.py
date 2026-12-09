from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = SCRIPT_DIR / "email_phishing_distilbert"
DEFAULT_MAX_LENGTH = 256
DEFAULT_MAX_CHARS = 8192


class EmailClassifier:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
            local_files_only=True,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()

    def _prepare_inputs(self, email_text: str) -> dict[str, torch.Tensor]:
        email_text = email_text.strip()[:DEFAULT_MAX_CHARS]
        if not email_text:
            raise ValueError("Email text must not be empty.")

        inputs = self.tokenizer(
            email_text,
            truncation=True,
            max_length=DEFAULT_MAX_LENGTH,
            return_tensors="pt",
        )
        return {name: value.to(self.device) for name, value in inputs.items()}

    def _predict_probabilities(
        self, inputs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        with torch.inference_mode():
            return torch.softmax(self.model(**inputs).logits, dim=-1)

    def classify(self, email_text: str) -> tuple[str, float]:
        probabilities = self._predict_probabilities(
            self._prepare_inputs(email_text)
        )[0]
        class_id = int(probabilities.argmax().item())
        label = self.model.config.id2label[class_id]
        confidence = float(probabilities[class_id].item())
        return label, confidence

    def explain(
        self, email_text: str, top_k: int = 10
    ) -> tuple[str, float, list[tuple[str, float]]]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        inputs = self._prepare_inputs(email_text)
        input_ids = inputs["input_ids"]
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
        special_ids = set(self.tokenizer.all_special_ids)
        mask_token_id = self.tokenizer.mask_token_id
        if mask_token_id is None:
            raise RuntimeError("The tokenizer does not define a mask token.")

        groups: list[tuple[str, list[int]]] = []
        for position, (token, token_id) in enumerate(
            zip(tokens, input_ids[0].tolist())
        ):
            if token_id in special_ids:
                continue
            if token.startswith("##") and groups:
                word, positions = groups[-1]
                groups[-1] = (word + token[2:], positions + [position])
            else:
                groups.append((token, [position]))

        base_probabilities = self._predict_probabilities(inputs)[0]
        class_id = int(base_probabilities.argmax().item())
        confidence = float(base_probabilities[class_id].item())
        impacts: list[tuple[str, float]] = []

        for start in range(0, len(groups), 16):
            batch_groups = groups[start : start + 16]
            masked_ids = input_ids.expand(len(batch_groups), -1).clone()
            for row, (_, positions) in enumerate(batch_groups):
                masked_ids[row, positions] = mask_token_id

            masked_inputs = {
                name: value.expand(len(batch_groups), -1).clone()
                for name, value in inputs.items()
            }
            masked_inputs["input_ids"] = masked_ids
            probabilities = self._predict_probabilities(masked_inputs)

            for (word, _), masked_probability in zip(
                batch_groups, probabilities[:, class_id]
            ):
                display_word = self.tokenizer.convert_tokens_to_string(
                    [word]
                ).strip()
                if display_word:
                    impacts.append(
                        (display_word, confidence - float(masked_probability))
                    )

        impacts.sort(key=lambda item: abs(item[1]), reverse=True)
        label = self.model.config.id2label[class_id]
        return label, confidence, impacts[:top_k]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify an email with the locally fine-tuned phishing model."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Email text to classify.")
    source.add_argument(
        "--file",
        type=Path,
        help="UTF-8 text file containing an email to classify.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Saved model directory (default: {DEFAULT_MODEL_DIR}).",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Show words whose masking most changes the predicted-class score.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    email_text = args.text if args.text is not None else args.file.read_text(
        encoding="utf-8"
    )

    classifier = EmailClassifier(args.model_dir)
    if args.explain:
        label, confidence, impacts = classifier.explain(email_text)
    else:
        label, confidence = classifier.classify(email_text)
    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.1%}")
    if args.explain:
        print("Change in predicted-class probability when each word is masked:")
        for word, impact in impacts:
            print(f"  {word!r}: {impact:+.1%}")


if __name__ == "__main__":
    main()
