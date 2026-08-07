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
) -> Dataset:
    """
    Tokenize prompts and answers.

    Prompt tokens receive label -100, so the model loss is calculated only
    for the answer tokens.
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

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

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

        return {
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
) -> Trainer:
    """Create a Trainer compatible with current or older APIs."""

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": validation_dataset,
        "data_collator": CausalLMCollator(tokenizer=tokenizer),
    }

    trainer_parameters = inspect.signature(
        Trainer.__init__
    ).parameters

    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    return Trainer(**trainer_kwargs)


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

    tokenizer = create_tokenizer(args)

    tokenized_train = tokenize_dataset(
        train_dataset,
        tokenizer,
        args.max_length,
        "Tokenizing train split",
    )

    tokenized_validation = tokenize_dataset(
        validation_dataset,
        tokenizer,
        args.max_length,
        "Tokenizing validation split",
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
