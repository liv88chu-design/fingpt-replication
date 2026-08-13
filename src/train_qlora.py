#!/usr/bin/env python3
"""
Train a causal language model for FinGPT sentiment classification with QLoRA.

Main features:
- Loads clean Hugging Face train and validation datasets.
- Uses the FinGPT Instruction / Input / Answer prompt format.
- Masks prompt tokens so loss is calculated only on the answer.
- Loads the base model with 4-bit NF4 quantization.
- Adds LoRA adapters with PEFT.
- Supports a small smoke test before full training.
- Never loads or uses the test split.

Example commands:

Data and prompt check only:
    python src/train_qlora.py --data-check-only

Smoke test:
    CUDA_VISIBLE_DEVICES=0 python src/train_qlora.py --smoke-test

Full training:
    CUDA_VISIBLE_DEVICES=0 python src/train_qlora.py
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, load_from_disk
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

# check_duplicates.py lives in the same src/ directory. Running this file as
# `python src/train_qlora.py` puts src/ on sys.path, so this direct import
# works (the same pattern prepare_splits.py uses). Reusing get_task_type()
# guarantees the train-time 3-class / 7-class split matches how the data
# splits themselves were built.
from check_duplicates import get_task_type


REQUIRED_COLUMNS = {"instruction", "input", "output"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tuning for the clean FinGPT sentiment dataset."
    )

    # Model and data paths
    parser.add_argument(
        "--model-id",
        default="meta-llama/Llama-2-7b-chat-hf",
        help="Hugging Face base-model ID or local model path.",
    )
    parser.add_argument(
        "--train-path",
        default="data/splits_clean/train",
        help="Hugging Face train dataset saved with save_to_disk().",
    )
    parser.add_argument(
        "--validation-path",
        default="data/splits_clean/validation",
        help="Hugging Face validation dataset saved with save_to_disk().",
    )
    parser.add_argument(
        "--output-dir",
        default="checkpoints/llama2_7b_qlora_clean",
        help="Directory for checkpoints and the final LoRA adapter.",
    )

    # Sequence and training settings
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--num-train-epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)

    # Class-weighted loss (for the imbalanced 7-class task ONLY).
    #
    # The dataset mixes two tasks: a 3-class task {negative, neutral, positive}
    # and a 7-class task {strong/moderately/mildly negative, neutral,
    # mildly/moderately/strong positive}. The string "neutral" is shared by
    # both. Weighting here targets the 7-class imbalance only:
    #   - Class weights are computed from 7-class training examples ONLY
    #     (task detected via get_task_type on the instruction), so the shared
    #     "neutral" weight reflects the 7-class neutral count, not the mixed
    #     count.
    #   - Only 7-class examples are re-weighted; every 3-class (and unknown)
    #     example keeps weight 1.0, preserving 3-class behavior.
    #
    # When --class-weight-scheme is not "none", each 7-class example's answer
    # loss is scaled by its per-label weight so rare classes (e.g. strong
    # negative / strong positive, ~1.3% of the 7-class train set) contribute
    # more gradient. Weights are normalized so the 7-class sample-weighted mean
    # weight is 1.0 (keeping the overall loss scale, and therefore the effective
    # learning rate, comparable to the unweighted run). Both train and
    # validation get the weights, so eval_loss becomes a *weighted* eval loss
    # and is NOT directly comparable to an unweighted (scheme="none") run's
    # eval_loss.
    parser.add_argument(
        "--class-weight-scheme",
        choices=["none", "inverse", "inverse_sqrt", "effective"],
        default="none",
        help=(
            "Per-label loss weighting scheme. 'none' reproduces the unweighted "
            "run exactly. 'inverse' = 1/count (aggressive), 'inverse_sqrt' = "
            "1/sqrt(count) (mild), 'effective' = Cui et al. effective number of "
            "samples (smooth, tuned by --class-weight-beta)."
        ),
    )
    parser.add_argument(
        "--class-weight-beta",
        type=float,
        default=0.9999,
        help=(
            "Beta for the 'effective' scheme (Cui et al. 2019). Closer to 1.0 "
            "gives more aggressive up-weighting of rare classes. Ignored by "
            "other schemes."
        ),
    )
    parser.add_argument(
        "--class-weight-cap",
        type=float,
        default=10.0,
        help=(
            "Maximum allowed ratio between the largest and smallest per-label "
            "weight, applied before normalization. Caps how strongly the "
            "rarest class can be up-weighted (stability guard). Use <= 0 to "
            "disable the cap."
        ),
    )

    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=16,
    )

    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    # LoRA settings
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.1)

    # Smoke-test settings
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a 10-step test with small train and validation subsets.",
    )
    parser.add_argument("--smoke-train-samples", type=int, default=64)
    parser.add_argument("--smoke-validation-samples", type=int, default=32)
    parser.add_argument("--smoke-max-steps", type=int, default=10)

    # Checks and optional behavior
    parser.add_argument(
        "--data-check-only",
        action="store_true",
        help="Check dataset paths and prompts without loading a tokenizer or model.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code supplied by the model repository.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download model files; only use the local cache.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint path to resume from.",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Disable gradient checkpointing.",
    )

    return parser.parse_args()


def validate_dataset(dataset: Dataset, name: str) -> None:
    """Validate required columns and basic dataset properties."""

    if not isinstance(dataset, Dataset):
        raise TypeError(
            f"{name} must be a Hugging Face Dataset, "
            f"but received {type(dataset).__name__}."
        )

    missing = REQUIRED_COLUMNS - set(dataset.column_names)
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {sorted(missing)}. "
            f"Available columns: {dataset.column_names}"
        )

    if len(dataset) == 0:
        raise ValueError(f"{name} is empty.")

    for column in REQUIRED_COLUMNS:
        null_count = sum(value is None for value in dataset[column])
        if null_count:
            raise ValueError(
                f"{name} contains {null_count} null values in '{column}'."
            )


def load_clean_datasets(
    train_path: str,
    validation_path: str,
) -> tuple[Dataset, Dataset]:
    """Load clean train and validation splits from disk."""

    train_dir = Path(train_path)
    validation_dir = Path(validation_path)

    if not train_dir.exists():
        raise FileNotFoundError(f"Train dataset not found: {train_dir}")

    if not validation_dir.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {validation_dir}"
        )

    try:
        train_dataset = load_from_disk(str(train_dir))
        validation_dataset = load_from_disk(str(validation_dir))
    except Exception as exc:
        raise RuntimeError(
            "Failed to load train or validation dataset with load_from_disk()."
        ) from exc

    validate_dataset(train_dataset, "Train dataset")
    validate_dataset(validation_dataset, "Validation dataset")

    return train_dataset, validation_dataset


def compute_class_weights(
    labels: list[str],
    scheme: str,
    beta: float,
    cap: float,
) -> dict[str, float]:
    """
    Compute per-label loss weights from a list of training labels.

    Steps:
    1. Count each label.
    2. Compute a raw weight per label according to `scheme`.
    3. Optionally cap the max/min raw-weight ratio at `cap` (stability guard).
    4. Normalize so the sample-weighted mean weight equals 1.0, which keeps the
       overall loss scale (and effective learning rate) comparable to the
       unweighted run.

    Returns a {label: weight} mapping. Labels are lower-cased and stripped to
    match how answers are normalized during tokenization.
    """

    normalized = [str(label).strip().lower() for label in labels]
    counts = Counter(normalized)

    if not counts:
        raise ValueError("Cannot compute class weights from an empty label list.")

    if scheme == "inverse":
        raw = {label: 1.0 / count for label, count in counts.items()}
    elif scheme == "inverse_sqrt":
        raw = {label: 1.0 / math.sqrt(count) for label, count in counts.items()}
    elif scheme == "effective":
        if not (0.0 < beta < 1.0):
            raise ValueError("--class-weight-beta must be in the open interval (0, 1).")
        # Effective number of samples: (1 - beta^n) / (1 - beta); weight is its
        # reciprocal so rarer classes get larger weights.
        raw = {
            label: (1.0 - beta) / (1.0 - beta**count)
            for label, count in counts.items()
        }
    else:
        raise ValueError(f"Unknown class-weight scheme: {scheme!r}")

    # Cap the dynamic range: clip large weights to (min_weight * cap).
    if cap and cap > 0:
        min_weight = min(raw.values())
        ceiling = min_weight * cap
        raw = {label: min(weight, ceiling) for label, weight in raw.items()}

    # Normalize so the sample-weighted mean weight is 1.0.
    total = len(normalized)
    weighted_sum = sum(counts[label] * weight for label, weight in raw.items())
    scale = total / weighted_sum

    return {label: weight * scale for label, weight in raw.items()}


def build_prompt(example: dict[str, Any]) -> str:
    """Create the FinGPT-style prompt without the answer."""

    instruction = str(example["instruction"]).strip()
    input_text = str(example["input"]).strip()

    return (
        f"Instruction: {instruction}\n"
        f"Input: {input_text}\n"
        "Answer:"
    )


def print_data_summary(
    train_dataset: Dataset,
    validation_dataset: Dataset,
) -> None:
    """Print dataset and prompt information without loading a model."""

    print("=" * 80)
    print("FinGPT QLoRA Data Check")
    print("=" * 80)
    print(f"Train rows:      {len(train_dataset)}")
    print(f"Validation rows: {len(validation_dataset)}")
    print(f"Train columns:   {train_dataset.column_names}")
    print()

    sample_count = min(3, len(train_dataset))

    for index in range(sample_count):
        example = train_dataset[index]
        prompt = build_prompt(example)

        print(f"--- Train example {index + 1} ---")
        print(prompt)
        print(f"Expected answer: {example['output']}")
        print()

    print("The test split is not loaded by this script.")
    print("=" * 80)


def select_smoke_subsets(
    train_dataset: Dataset,
    validation_dataset: Dataset,
    train_samples: int,
    validation_samples: int,
    seed: int,
) -> tuple[Dataset, Dataset]:
    """Create deterministic small subsets for a smoke test."""

    train_count = min(train_samples, len(train_dataset))
    validation_count = min(validation_samples, len(validation_dataset))

    smoke_train = (
        train_dataset.shuffle(seed=seed)
        .select(range(train_count))
    )
    smoke_validation = (
        validation_dataset.shuffle(seed=seed)
        .select(range(validation_count))
    )

    return smoke_train, smoke_validation


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: Any,
    max_length: int,
    description: str,
    label_weights: dict[str, float] | None = None,
) -> Dataset:
    """
    Tokenize prompts and answers.

    Prompt tokens receive label -100, so the model loss is calculated only
    for the answer tokens.

    If `label_weights` is provided, each tokenized example gains a scalar
    "weight" field. `label_weights` maps 7-class labels to weights, so the
    weight is applied only to 7-class examples (task detected from the
    instruction via get_task_type); 3-class and unknown-task examples always
    get weight 1.0, preserving their unweighted behavior. Any 7-class label
    absent from the mapping also defaults to 1.0. The weight is consumed by
    WeightedTrainer.compute_loss.
    """

    if max_length < 32:
        raise ValueError("--max-length must be at least 32.")

    eos_token = tokenizer.eos_token

    if eos_token is None:
        raise ValueError("Tokenizer does not define an EOS token.")

    def tokenize_example(example: dict[str, Any]) -> dict[str, list[int]]:
        prompt = build_prompt(example)
        answer = str(example["output"]).strip().lower()

        if not answer:
            raise ValueError("Encountered an empty output label.")

        answer_text = f" {answer}{eos_token}"

        answer_ids = tokenizer(
            answer_text,
            add_special_tokens=False,
        )["input_ids"]

        if len(answer_ids) >= max_length:
            raise ValueError(
                "Answer token length is greater than or equal to max_length."
            )

        # Reserve enough space so answer tokens are never removed.
        maximum_prompt_length = max_length - len(answer_ids)

        prompt_ids = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=maximum_prompt_length,
        )["input_ids"]

        input_ids = prompt_ids + answer_ids
        attention_mask = [1] * len(input_ids)
        labels = ([-100] * len(prompt_ids)) + answer_ids.copy()

        if not (
            len(input_ids)
            == len(attention_mask)
            == len(labels)
        ):
            raise RuntimeError("Tokenized feature lengths do not match.")

        features: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        if label_weights is not None:
            # Class weights apply to the 7-class task only. 3-class (and any
            # unknown-task) examples keep weight 1.0 so their loss contribution
            # is unchanged. Task type comes from the same get_task_type() used
            # to build the data splits.
            if get_task_type(example["instruction"]) == "7-class":
                features["weight"] = float(label_weights.get(answer, 1.0))
            else:
                features["weight"] = 1.0

        return features

    return dataset.map(
        tokenize_example,
        remove_columns=dataset.column_names,
        desc=description,
    )


@dataclass
class CausalLMCollator:
    """
    Dynamically pad causal-LM batches.

    Input IDs use tokenizer.pad_token_id.
    Attention masks use 0.
    Label padding uses -100 so padded positions are ignored by the loss.
    """

    tokenizer: Any
    pad_to_multiple_of: int = 8

    def __call__(
        self,
        features: list[dict[str, list[int]]],
    ) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("Received an empty batch.")

        max_length = max(len(feature["input_ids"]) for feature in features)

        if self.pad_to_multiple_of:
            max_length = int(
                math.ceil(max_length / self.pad_to_multiple_of)
                * self.pad_to_multiple_of
            )

        pad_token_id = self.tokenizer.pad_token_id

        if pad_token_id is None:
            raise ValueError("Tokenizer does not define a pad token ID.")

        batch_input_ids: list[list[int]] = []
        batch_attention_masks: list[list[int]] = []
        batch_labels: list[list[int]] = []
        batch_weights: list[float] = []
        has_weights = all("weight" in feature for feature in features)

        for feature in features:
            input_ids = list(feature["input_ids"])
            attention_mask = list(feature["attention_mask"])
            labels = list(feature["labels"])

            padding_length = max_length - len(input_ids)

            input_ids.extend([pad_token_id] * padding_length)
            attention_mask.extend([0] * padding_length)
            labels.extend([-100] * padding_length)

            batch_input_ids.append(input_ids)
            batch_attention_masks.append(attention_mask)
            batch_labels.append(labels)

            if has_weights:
                batch_weights.append(float(feature["weight"]))

        batch = {
            "input_ids": torch.tensor(
                batch_input_ids,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                batch_attention_masks,
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                batch_labels,
                dtype=torch.long,
            ),
        }

        if has_weights:
            batch["weight"] = torch.tensor(batch_weights, dtype=torch.float)

        return batch


class WeightedTrainer(Trainer):
    """
    Trainer that adds per-class weights to the stock causal-LM loss WITHOUT
    changing its aggregation, so the only difference from the baseline
    (scheme="none") run is the class weighting itself.

    The reduction mirrors transformers 5.14.1's ForCausalLMLoss /
    fixed_cross_entropy exactly:

    - Per-token, unreduced, shifted cross-entropy is computed. Prompt and
      padding tokens carry label -100, contribute exactly 0, and are excluded
      from the token counts.
    - Each example's scalar class weight is broadcast across that example's
      answer tokens and multiplied into the token losses.
    - Normalization follows Trainer.training_step's gradient-accumulation
      contract in this version:

          if (not self.model_accepts_loss_kwargs or num_items_in_batch is None)
                  and self.compute_loss_func is None:
              loss = loss / self.current_gradient_accumulation_steps

      We do not set compute_loss_func, so:
        * When `num_items_in_batch` is provided (the models-accept-loss-kwargs
          path used during training), training_step does NOT divide by the
          gradient-accumulation steps, so we return SUM(token losses) /
          num_items_in_batch (matching fixed_cross_entropy's reduction="sum"
          branch).
        * Otherwise (e.g. evaluation), we return the MEAN over valid answer
          tokens (matching reduction="mean"); training_step performs any
          gradient-accumulation division in that path.

    With every weight equal to 1.0 this reproduces the stock causal-LM loss
    numerically: identical per-token terms and identical denominator.
    """

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> Any:
        weights = inputs.pop("weight", None)
        labels = inputs.pop("labels")

        outputs = model(**inputs)
        # Upcast logits to fp32 before the loss, matching ForCausalLMLoss.
        logits = outputs.logits.float()

        # Shift so position t predicts token t+1 (standard causal-LM alignment).
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)

        batch_size, answer_positions, vocab_size = shift_logits.shape

        # Unreduced per-token cross-entropy; -100 positions contribute exactly 0.
        token_loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(batch_size, answer_positions)

        if weights is not None:
            # Broadcast each example's scalar class weight across its answer
            # tokens, then scale the per-token losses.
            weights = weights.to(token_loss.dtype).view(batch_size, 1)
            token_loss = token_loss * weights

        if num_items_in_batch is not None:
            # Sum of (weighted) token losses divided by the number of answer
            # tokens in the gradient-accumulation window. training_step does NOT
            # divide this by the gradient-accumulation steps.
            denominator = num_items_in_batch
            if torch.is_tensor(denominator):
                denominator = denominator.to(token_loss.device)
            loss = token_loss.sum() / denominator
        else:
            # Mean over valid answer tokens (reduction="mean" equivalent);
            # training_step applies the gradient-accumulation division here.
            valid_tokens = (shift_labels != -100).sum().clamp(min=1)
            loss = token_loss.sum() / valid_tokens

        return (loss, outputs) if return_outputs else loss


def create_tokenizer(args: argparse.Namespace) -> Any:
    """Load and configure the tokenizer."""

    print(f"Loading tokenizer: {args.model_id}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(
                "Tokenizer has neither a pad token nor an EOS token."
            )

        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    print(f"Tokenizer vocabulary size: {len(tokenizer)}")
    print(f"PAD token: {tokenizer.pad_token!r}")
    print(f"EOS token: {tokenizer.eos_token!r}")

    return tokenizer


def create_model(
    args: argparse.Namespace,
    tokenizer: Any,
) -> Any:
    """Load the 4-bit base model and attach LoRA adapters."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. QLoRA training requires an available GPU."
        )

    current_device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(current_device)

    free_memory, total_memory = torch.cuda.mem_get_info(current_device)

    print(f"CUDA device: {current_device} ({device_name})")
    print(
        "GPU memory before model load: "
        f"{free_memory / 1024**3:.2f} GiB free / "
        f"{total_memory / 1024**3:.2f} GiB total"
    )

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    print(f"4-bit compute dtype: {compute_dtype}")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model_kwargs: dict[str, Any] = {
        "quantization_config": quantization_config,
        "device_map": {"": current_device},
        "trust_remote_code": args.trust_remote_code,
        "local_files_only": args.local_files_only,
    }

    # Transformers 5 uses dtype. Older versions commonly use torch_dtype.
    model_parameters = inspect.signature(
        AutoModelForCausalLM.from_pretrained
    ).parameters

    if "dtype" in model_parameters:
        model_kwargs["dtype"] = compute_dtype
    else:
        model_kwargs["torch_dtype"] = compute_dtype

    print(f"Loading 4-bit model: {args.model_id}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        **model_kwargs,
    )

    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    gradient_checkpointing = not args.no_gradient_checkpointing

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=gradient_checkpointing,
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules="all-linear",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model


def create_training_arguments(
    args: argparse.Namespace,
    output_dir: str,
    use_bf16: bool,
) -> TrainingArguments:
    """
    Build TrainingArguments while supporting newer and older argument names.
    """

    smoke_test = args.smoke_test

    eval_steps = 5 if smoke_test else args.eval_steps
    save_steps = 5 if smoke_test else args.save_steps
    logging_steps = 1 if smoke_test else args.logging_steps

    kwargs: dict[str, Any] = {
        "output_dir": output_dir,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": (
            args.per_device_train_batch_size
        ),
        "per_device_eval_batch_size": (
            args.per_device_eval_batch_size
        ),
        "gradient_accumulation_steps": (
            args.gradient_accumulation_steps
        ),
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": "cosine",
        "logging_strategy": "steps",
        "logging_steps": logging_steps,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "tf32": True,
        "gradient_checkpointing": (
            not args.no_gradient_checkpointing
        ),
        "optim": "adamw_torch",
        "report_to": [],
        "remove_unused_columns": False,
        "seed": args.seed,
        "data_seed": args.seed,
        "dataloader_num_workers": 2,
    }

    if smoke_test:
        kwargs["max_steps"] = args.smoke_max_steps

    parameters = inspect.signature(
        TrainingArguments.__init__
    ).parameters

    # Some transformers versions no longer accept overwrite_output_dir.
    if "overwrite_output_dir" in parameters:
        kwargs["overwrite_output_dir"] = False

    # Some transformers versions no longer accept save_safetensors.
    if "save_safetensors" in parameters:
        kwargs["save_safetensors"] = True

    # Transformers 5 uses eval_strategy. Older versions may use
    # evaluation_strategy.
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = "steps"
    else:
        raise RuntimeError(
            "TrainingArguments supports neither eval_strategy nor "
            "evaluation_strategy."
        )

    kwargs["eval_steps"] = eval_steps

    return TrainingArguments(**kwargs)


def create_trainer(
    model: Any,
    tokenizer: Any,
    training_args: TrainingArguments,
    train_dataset: Dataset,
    validation_dataset: Dataset,
    use_weighted_loss: bool = False,
) -> Trainer:
    """Create a Trainer compatible with current or older APIs.

    When `use_weighted_loss` is True, a WeightedTrainer is used so per-example
    class weights are applied to the loss; otherwise the stock Trainer is used
    (byte-for-byte identical behavior to an unweighted run).
    """

    trainer_class = WeightedTrainer if use_weighted_loss else Trainer

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": CausalLMCollator(tokenizer=tokenizer),
    }

    trainer_parameters = inspect.signature(
        trainer_class.__init__
    ).parameters

    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    return trainer_class(**trainer_kwargs)


def save_run_configuration(
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    """Save non-secret command-line settings for reproducibility."""

    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = output_dir / "run_config.json"

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(
            vars(args),
            file,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Saved run configuration: {config_path}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    print("=" * 80)
    print("FinGPT Clean-Data QLoRA Training")
    print("=" * 80)
    print(f"Model:           {args.model_id}")
    print(f"Train path:      {args.train_path}")
    print(f"Validation path: {args.validation_path}")
    print(f"Smoke test:      {args.smoke_test}")
    print()

    train_dataset, validation_dataset = load_clean_datasets(
        args.train_path,
        args.validation_path,
    )

    if args.data_check_only:
        print_data_summary(train_dataset, validation_dataset)
        return

    if args.smoke_test:
        train_dataset, validation_dataset = select_smoke_subsets(
            train_dataset=train_dataset,
            validation_dataset=validation_dataset,
            train_samples=args.smoke_train_samples,
            validation_samples=args.smoke_validation_samples,
            seed=args.seed,
        )

        output_dir = Path(f"{args.output_dir}_smoke")
    else:
        output_dir = Path(args.output_dir)

    print(f"Training rows used:   {len(train_dataset)}")
    print(f"Validation rows used: {len(validation_dataset)}")
    print(f"Output directory:     {output_dir}")
    print()

    save_run_configuration(args, output_dir)

    use_weighted_loss = args.class_weight_scheme != "none"
    label_weights: dict[str, float] | None = None

    if use_weighted_loss:
        # Weights come from 7-class training examples ONLY, so the shared
        # "neutral" label is counted under the 7-class task rather than mixed
        # with 3-class neutral examples.
        train_task_types = [
            get_task_type(instruction)
            for instruction in train_dataset["instruction"]
        ]
        seven_class_labels = [
            str(output).strip().lower()
            for output, task_type in zip(
                train_dataset["output"], train_task_types
            )
            if task_type == "7-class"
        ]

        if not seven_class_labels:
            raise ValueError(
                "Class-weighted loss was requested, but the train split "
                "contains no 7-class examples."
            )

        seven_class_counts = dict(
            sorted(
                Counter(seven_class_labels).items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )

        label_weights = compute_class_weights(
            labels=seven_class_labels,
            scheme=args.class_weight_scheme,
            beta=args.class_weight_beta,
            cap=args.class_weight_cap,
        )

        weights_path = output_dir / "class_weights.json"
        with weights_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "scheme": args.class_weight_scheme,
                    "beta": args.class_weight_beta,
                    "cap": args.class_weight_cap,
                    "task_scope": "7-class",
                    "seven_class_train_counts": seven_class_counts,
                    "weights": label_weights,
                },
                file,
                indent=2,
                ensure_ascii=False,
            )

        print(
            f"Class-weighted loss enabled (scheme={args.class_weight_scheme}, "
            "7-class only; 3-class examples keep weight 1.0)."
        )
        print(f"7-class train examples: {len(seven_class_labels)}")
        print("7-class train counts and weights:")
        for label, count in seven_class_counts.items():
            print(
                f"  {label:<24} count={count:<6} "
                f"weight={label_weights[label]:.4f}"
            )
        print(f"Saved class weights: {weights_path}")
        print()

    tokenizer = create_tokenizer(args)

    tokenized_train = tokenize_dataset(
        train_dataset,
        tokenizer,
        args.max_length,
        "Tokenizing train split",
        label_weights=label_weights,
    )

    tokenized_validation = tokenize_dataset(
        validation_dataset,
        tokenizer,
        args.max_length,
        "Tokenizing validation split",
        label_weights=label_weights,
    )

    print()
    print("Tokenization complete.")
    print(
        "First tokenized train length:",
        len(tokenized_train[0]["input_ids"]),
    )
    print(
        "Answer tokens in first train example:",
        sum(label != -100 for label in tokenized_train[0]["labels"]),
    )
    print()

    model = create_model(args, tokenizer)

    use_bf16 = torch.cuda.is_bf16_supported()

    training_args = create_training_arguments(
        args=args,
        output_dir=str(output_dir),
        use_bf16=use_bf16,
    )

    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        train_dataset=tokenized_train,
        validation_dataset=tokenized_validation,
        use_weighted_loss=use_weighted_loss,
    )

    print()
    print("=" * 80)
    print("Starting smoke test" if args.smoke_test else "Starting full training")
    print("=" * 80)

    train_result = trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint
    )

    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    validation_metrics = trainer.evaluate()
    trainer.log_metrics("validation", validation_metrics)
    trainer.save_metrics("validation", validation_metrics)

    final_adapter_dir = output_dir / "final_adapter"
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    print()
    print("=" * 80)
    print("Training completed successfully.")
    print(f"Final adapter saved to: {final_adapter_dir}")
    print("The test split was not used.")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(
            f"\n[ERROR] {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
