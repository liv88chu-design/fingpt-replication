#!/usr/bin/env python3
"""
Evaluate the trained QLoRA adapter on the held-out FinGPT sentiment test split.

This script:
- Loads the clean Hugging Face test split (never used during training).
- Builds prompts with the exact same `build_prompt()` function used by
  src/train_qlora.py, so the prompt format is guaranteed to match training.
- Loads the base model in 4-bit (NF4) and attaches the final LoRA adapter
  in inference mode. The base model and adapter weights are never modified.
- Generates one greedy completion per test example.
- Parses each completion into a sentiment label by matching it against the
  label set named in that example's own instruction string.
- Splits results into the 3-class task (tweet/news, negative/neutral/positive)
  and the 7-class task (news, strong..mild..neutral..mild..strong) and scores
  them separately.
- Counts generations that could not be parsed into any valid label.
- Writes metrics, confusion matrices, and raw predictions under
  results/test_evaluation/.

Example command:

    CUDA_VISIBLE_DEVICES=0 python src/evaluate_qlora.py \\
        --model-id meta-llama/Llama-2-7b-chat-hf \\
        --adapter-path checkpoints/llama2_7b_qlora_clean/final_adapter \\
        --test-path data/splits_clean/test \\
        --output-dir results/test_evaluation
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from datasets import Dataset, load_from_disk
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# Reuse the exact prompt builder used during training so the eval prompt
# format can never drift from the training prompt format.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_qlora import build_prompt  # noqa: E402

INVALID_LABEL = "invalid"

# The two task label sets found in data/splits_clean/test. Order matters:
# it is used as the canonical row/column order in reports and confusion
# matrices, and (via sorting by length) for substring-match parsing.
THREE_CLASS_LABELS = ["negative", "neutral", "positive"]
SEVEN_CLASS_LABELS = [
    "strong negative",
    "moderately negative",
    "mildly negative",
    "neutral",
    "mildly positive",
    "moderately positive",
    "strong positive",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained QLoRA adapter on the test split."
    )

    parser.add_argument(
        "--model-id",
        default="meta-llama/Llama-2-7b-chat-hf",
        help="Base model ID or local path (must match training).",
    )
    parser.add_argument(
        "--adapter-path",
        default="checkpoints/llama2_7b_qlora_clean/final_adapter",
        help="Path to the trained LoRA adapter directory.",
    )
    parser.add_argument(
        "--test-path",
        default="data/splits_clean/test",
        help="Hugging Face test dataset saved with save_to_disk().",
    )
    parser.add_argument(
        "--output-dir",
        default="results/test_evaluation",
        help="Directory to write metrics, confusion matrices, and predictions.",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Max prompt token length (same default as training).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=8,
        help="Max number of new tokens to generate for the answer.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of prompts generated per batch.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of test examples, for a quick dry run.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
    )

    return parser.parse_args()


# --------------------------------------------------------------------------
# Task identification and label parsing
# --------------------------------------------------------------------------


def infer_label_set(instruction: str) -> list[str]:
    """
    Recover the exact allowed label set for one example from its own
    instruction string, e.g.
    "... choose an answer from {negative/neutral/positive}." ->
    ["negative", "neutral", "positive"]

    This is derived directly from the data rather than hard-coded per
    instruction wording, so it is robust to the two different 3-class
    instruction phrasings (tweet vs. news) in the test split.
    """

    match = re.search(r"\{([^}]+)\}", instruction)
    if not match:
        raise ValueError(
            f"Could not find a {{label/set}} in instruction: {instruction!r}"
        )

    labels = [label.strip().lower() for label in match.group(1).split("/")]
    labels = [label for label in labels if label]

    if not labels:
        raise ValueError(f"Empty label set parsed from instruction: {instruction!r}")

    return labels


def task_name_for_label_set(labels: list[str]) -> str:
    if set(labels) == set(THREE_CLASS_LABELS):
        return "3class"
    if set(labels) == set(SEVEN_CLASS_LABELS):
        return "7class"
    raise ValueError(f"Unrecognized label set: {labels}")


def clean_generated_text(text: str) -> str:
    """Isolate the model's first line of output and normalize it."""

    # Only look at text generated after "Answer:" up to the first newline;
    # the model is trained to stop right after the label + EOS, but base
    # model drift or truncation can add trailing text.
    first_line = text.strip().split("\n")[0]
    normalized = first_line.strip().lower()
    # Strip common trailing punctuation the model might emit.
    normalized = normalized.strip(" .,;:!\"'`")
    return normalized


def parse_prediction(generated_text: str, allowed_labels: list[str]) -> str:
    """
    Parse a generated completion into one of `allowed_labels`, or return
    INVALID_LABEL if no allowed label can be recovered.

    Matching order:
    1. Exact match after normalization.
    2. Substring match, longest label first, so multi-word labels like
       "moderately positive" are preferred over any label wording that
       could otherwise appear to overlap when the model adds extra text
       (e.g. "The sentiment is moderately positive.").
    """

    normalized = clean_generated_text(generated_text)

    if normalized in allowed_labels:
        return normalized

    for label in sorted(allowed_labels, key=len, reverse=True):
        if label in normalized:
            return label

    return INVALID_LABEL


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------


def load_tokenizer(args: argparse.Namespace) -> Any:
    """
    Load the tokenizer that was saved alongside the final adapter. This is
    the exact tokenizer state (pad token, vocabulary) used at the end of
    training, so eval tokenization matches training tokenization.
    """

    print(f"Loading tokenizer from adapter directory: {args.adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.adapter_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Left padding is required for correct batched generation: with right
    # padding, generated continuations would start at different absolute
    # positions per row and decoding the "new" tokens would be misaligned.
    tokenizer.padding_side = "left"

    return tokenizer


def load_model(args: argparse.Namespace, tokenizer: Any) -> Any:
    """Load the 4-bit base model and attach the trained LoRA adapter (frozen)."""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires a GPU.")

    current_device = torch.cuda.current_device()
    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    print(f"Loading base model in 4-bit: {args.model_id}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=quantization_config,
        device_map={"": current_device},
        dtype=compute_dtype,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id

    print(f"Attaching LoRA adapter: {args.adapter_path}")
    model = PeftModel.from_pretrained(
        base_model,
        args.adapter_path,
        is_trainable=False,
    )
    model.eval()

    return model


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------


def batched(items: list[Any], batch_size: int) -> list[list[Any]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def generate_predictions(
    model: Any,
    tokenizer: Any,
    dataset: Dataset,
    max_length: int,
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    """Generate one raw completion string per example, in dataset order."""

    prompts = [build_prompt(example) for example in dataset]
    raw_outputs: list[str] = []

    index_batches = batched(list(range(len(prompts))), batch_size)

    for batch_number, index_batch in enumerate(index_batches, start=1):
        batch_prompts = [prompts[i] for i in index_batch]

        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_length = encoded["input_ids"].shape[1]
        new_token_ids = generated_ids[:, prompt_length:]
        decoded = tokenizer.batch_decode(new_token_ids, skip_special_tokens=True)
        raw_outputs.extend(decoded)

        print(
            f"Generated batch {batch_number}/{len(index_batches)} "
            f"({len(raw_outputs)}/{len(prompts)} examples)"
        )

    return raw_outputs


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


@dataclass
class TaskResult:
    task: str
    labels: list[str]
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    per_class: dict[str, dict[str, float]]
    invalid_count: int
    total_count: int
    confusion_matrix: pd.DataFrame = field(repr=False)


def score_task(task: str, labels: list[str], y_true: list[str], y_pred: list[str]) -> TaskResult:
    invalid_count = sum(prediction == INVALID_LABEL for prediction in y_pred)

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }

    prediction_columns = labels + [INVALID_LABEL]
    confusion = pd.crosstab(
        pd.Series(y_true, name="true"),
        pd.Series(y_pred, name="predicted"),
        dropna=False,
    ).reindex(index=labels, columns=prediction_columns, fill_value=0)

    return TaskResult(
        task=task,
        labels=labels,
        accuracy=float(accuracy),
        macro_precision=float(macro_precision),
        macro_recall=float(macro_recall),
        macro_f1=float(macro_f1),
        weighted_f1=float(weighted_f1),
        per_class=per_class,
        invalid_count=int(invalid_count),
        total_count=len(y_true),
        confusion_matrix=confusion,
    )


def write_task_outputs(result: TaskResult, output_dir: Path) -> None:
    metrics_payload = {
        "task": result.task,
        "labels": result.labels,
        "total_examples": result.total_count,
        "invalid_predictions": result.invalid_count,
        "accuracy": result.accuracy,
        "macro_precision": result.macro_precision,
        "macro_recall": result.macro_recall,
        "macro_f1": result.macro_f1,
        "weighted_f1": result.weighted_f1,
        "per_class": result.per_class,
    }

    metrics_path = output_dir / f"metrics_{result.task}.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)
    print(f"Wrote {metrics_path}")

    confusion_path = output_dir / f"confusion_matrix_{result.task}.csv"
    result.confusion_matrix.to_csv(confusion_path)
    print(f"Wrote {confusion_path}")


def write_summary(results: list[TaskResult], output_dir: Path) -> None:
    lines = ["FinGPT QLoRA Test Evaluation Summary", "=" * 60, ""]

    for result in results:
        lines.append(f"[{result.task}] ({result.total_count} examples)")
        lines.append(f"  Invalid predictions: {result.invalid_count}")
        lines.append(f"  Accuracy:            {result.accuracy:.4f}")
        lines.append(f"  Macro precision:     {result.macro_precision:.4f}")
        lines.append(f"  Macro recall:        {result.macro_recall:.4f}")
        lines.append(f"  Macro F1:            {result.macro_f1:.4f}")
        lines.append(f"  Weighted F1:         {result.weighted_f1:.4f}")
        lines.append("  Per-class:")
        for label, stats in result.per_class.items():
            lines.append(
                f"    {label:22s} "
                f"precision={stats['precision']:.4f} "
                f"recall={stats['recall']:.4f} "
                f"f1={stats['f1']:.4f} "
                f"support={stats['support']}"
            )
        lines.append("")

    summary_path = output_dir / "summary.txt"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {summary_path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("FinGPT QLoRA Test Evaluation")
    print("=" * 80)
    print(f"Base model:    {args.model_id}")
    print(f"Adapter path:  {args.adapter_path}")
    print(f"Test path:     {args.test_path}")
    print(f"Output dir:    {output_dir}")
    print()

    test_dataset = load_from_disk(args.test_path)
    if args.limit is not None:
        test_dataset = test_dataset.select(range(min(args.limit, len(test_dataset))))

    print(f"Test rows: {len(test_dataset)}")

    label_sets = [infer_label_set(example["instruction"]) for example in test_dataset]
    tasks = [task_name_for_label_set(labels) for labels in label_sets]

    tokenizer = load_tokenizer(args)
    model = load_model(args, tokenizer)

    current_device = torch.cuda.current_device()
    torch.cuda.reset_peak_memory_stats(current_device)

    generation_start = time.monotonic()
    raw_outputs = generate_predictions(
        model=model,
        tokenizer=tokenizer,
        dataset=test_dataset,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    generation_seconds = time.monotonic() - generation_start

    peak_memory_allocated_gib = torch.cuda.max_memory_allocated(current_device) / 1024**3
    peak_memory_reserved_gib = torch.cuda.max_memory_reserved(current_device) / 1024**3

    print(
        f"Generation runtime: {generation_seconds:.2f}s "
        f"for {len(raw_outputs)} examples "
        f"({generation_seconds / max(len(raw_outputs), 1):.3f}s/example)"
    )
    print(
        f"Peak GPU memory: {peak_memory_allocated_gib:.2f} GiB allocated, "
        f"{peak_memory_reserved_gib:.2f} GiB reserved"
    )

    records = []
    for example, labels, task, raw_output in zip(
        test_dataset, label_sets, tasks, raw_outputs
    ):
        true_label = str(example["output"]).strip().lower()
        predicted_label = parse_prediction(raw_output, labels)
        records.append(
            {
                "task": task,
                "instruction": example["instruction"],
                "input": example["input"],
                "true_label": true_label,
                "raw_generation": raw_output,
                "predicted_label": predicted_label,
                "correct": true_label == predicted_label,
            }
        )

    predictions_df = pd.DataFrame.from_records(records)
    predictions_path = output_dir / "predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)
    print(f"Wrote {predictions_path}")

    task_definitions = {
        "3class": THREE_CLASS_LABELS,
        "7class": SEVEN_CLASS_LABELS,
    }

    results = []
    for task, labels in task_definitions.items():
        subset = predictions_df[predictions_df["task"] == task]
        if subset.empty:
            print(f"No examples found for task {task!r}; skipping.")
            continue

        result = score_task(
            task=task,
            labels=labels,
            y_true=subset["true_label"].tolist(),
            y_pred=subset["predicted_label"].tolist(),
        )
        write_task_outputs(result, output_dir)
        results.append(result)

    write_summary(results, output_dir)

    run_config = {
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "test_path": args.test_path,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "limit": args.limit,
        "total_examples": len(test_dataset),
        "generation_seconds": generation_seconds,
        "seconds_per_example": generation_seconds / max(len(raw_outputs), 1),
        "peak_gpu_memory_allocated_gib": peak_memory_allocated_gib,
        "peak_gpu_memory_reserved_gib": peak_memory_reserved_gib,
        "cuda_device_index": current_device,
        "cuda_device_name": torch.cuda.get_device_name(current_device),
    }
    run_config_path = output_dir / "eval_run_config.json"
    with run_config_path.open("w", encoding="utf-8") as file:
        json.dump(run_config, file, indent=2)
    print(f"Wrote {run_config_path}")

    print()
    print("=" * 80)
    print("Evaluation complete.")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
