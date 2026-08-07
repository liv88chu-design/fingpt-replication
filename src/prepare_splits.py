"""
prepare_splits.py

Builds clean train / validation / test splits for the FinGPT sentiment
dataset with no duplicate leakage.

Usage:
    python src/prepare_splits.py

It is recommended to run this on the server and use tee to save the output
to a file at the same time:
    python src/prepare_splits.py | tee results/split_summary.txt

Procedure:
    1. Load the original dataset (does not modify the original data; only
       derives new objects from it).
    2. Clean the columns (instruction/input strip; output strip + lower).
    3. Use get_task_type() from check_duplicates.py to determine
       3-class / 7-class / unknown.
    4. Remove duplicate rows where (instruction, input, output) are all
       identical.
    5. Use "task_type::output" as the stratification key, and split into
       train 80% / validation 10% / test 10%.
    6. Save to data/splits_clean/{train,validation,test}.
    7. Verify that the inputs across the three splits have no overlap
       (avoiding leakage), and that their total equals the deduplicated row
       count; a failed check raises an error immediately instead of being
       silently skipped.

Output is printed to the terminal only; this script does not create a
summary file itself.
"""

import sys
from collections import Counter
from pathlib import Path

from datasets import Dataset
from datasets import load_from_disk
from sklearn.model_selection import train_test_split

# check_duplicates.py lives in the same src/ directory as this file. When
# Python runs a script, it automatically adds the script's directory to
# sys.path, so this import works directly without any extra path handling.
from check_duplicates import get_task_type

DATA_PATH = "data/fingpt-sentiment-train"
OUTPUT_DIR = Path("data/splits_clean")

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_STATE = 42


def load_and_clean_dataset(path: str):
    """Load the original dataset and return cleaned columns (does not modify the original dataset object)."""
    try:
        dataset = load_from_disk(path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load dataset from '{path}'. Please check that the "
            f"path is correct and that it was saved with "
            f"datasets.save_to_disk(). Original error: {exc}"
        ) from exc

    required_columns = {"instruction", "input", "output"}
    missing = required_columns - set(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    instructions = [str(x).strip() for x in dataset["instruction"]]
    inputs = [str(x).strip() for x in dataset["input"]]
    outputs = [str(x).strip().lower() for x in dataset["output"]]

    return dataset, instructions, inputs, outputs


def deduplicate(instructions, inputs, outputs):
    """Remove duplicate rows where (instruction, input, output) are all identical, keeping the first occurrence."""
    seen = set()
    keep_indices = []
    for i, row in enumerate(zip(instructions, inputs, outputs)):
        if row not in seen:
            seen.add(row)
            keep_indices.append(i)
    return keep_indices


def print_label_distribution(title: str, outputs):
    counter = Counter(outputs)
    total = len(outputs)
    print(f"\n{title} label distribution:")
    for label, count in counter.most_common():
        pct = count / total * 100 if total else 0.0
        print(f"  {label:25s} {count:6d} ({pct:.2f}%)")


def print_task_type_counts(title: str, task_types):
    counter = Counter(task_types)
    print(f"\n{title} task type counts:")
    print(f"  3-class: {counter['3-class']}")
    print(f"  7-class: {counter['7-class']}")
    print(f"  unknown: {counter['unknown']}")


def stratified_split(indices, strat_keys):
    """
    Splits indices in two stratified stages:
        1. train (80%) vs temp (20%)
        2. temp is then split evenly into validation (10%) / test (10%)
    Both stages use stratification, so the task_type/label proportions stay
    close to matching across splits.
    """
    try:
        train_idx, temp_idx = train_test_split(
            indices,
            test_size=(VAL_RATIO + TEST_RATIO),
            stratify=strat_keys,
            random_state=RANDOM_STATE,
        )
    except ValueError as exc:
        raise ValueError(
            "Stage-1 stratified split failed. This usually means some "
            "stratification key (a task_type::output combination) occurs "
            "too few times (< 2) to be split between train and temp. "
            f"Original error: {exc}"
        ) from exc

    # Build an index -> strat_key mapping with a dict to avoid an O(n^2)
    # lookup via list.index().
    index_to_key = dict(zip(indices, strat_keys))
    temp_keys = [index_to_key[i] for i in temp_idx]
    try:
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=0.5,
            stratify=temp_keys,
            random_state=RANDOM_STATE,
        )
    except ValueError as exc:
        raise ValueError(
            "Stage-2 stratified split failed. This usually means some "
            "stratification key occurs too few times (< 2) within the temp "
            f"set to be split evenly into validation/test. Original error: {exc}"
        ) from exc

    return train_idx, val_idx, test_idx


def verify_no_overlap(train_ds, val_ds, test_ds, expected_total: int):
    """Verify there is no input overlap between the three splits, and that their total equals the deduplicated row count."""
    train_inputs = set(train_ds["input"])
    val_inputs = set(val_ds["input"])
    test_inputs = set(test_ds["input"])

    overlap_train_val = train_inputs & val_inputs
    overlap_train_test = train_inputs & test_inputs
    overlap_val_test = val_inputs & test_inputs

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise RuntimeError(
            "Detected input overlap; there is data leakage between splits!\n"
            f"  train and validation: {len(overlap_train_val)} rows\n"
            f"  train and test:       {len(overlap_train_test)} rows\n"
            f"  validation and test:  {len(overlap_val_test)} rows"
        )

    total = len(train_ds) + len(val_ds) + len(test_ds)
    if total != expected_total:
        raise RuntimeError(
            f"Split total ({total}) does not match the deduplicated row "
            f"count ({expected_total})!"
        )

    print("\n--- Input overlap verification ---")
    print("train ∩ validation: 0 (OK)")
    print("train ∩ test:       0 (OK)")
    print("validation ∩ test:  0 (OK)")
    print(f"train + validation + test = {total} == unique rows ({expected_total}) (OK)")


def main():
    print("=" * 80)
    print("Prepare Clean Train / Validation / Test Splits")
    print("=" * 80)

    dataset, instructions, inputs, outputs = load_and_clean_dataset(DATA_PATH)
    original_rows = len(dataset)
    print(f"Original rows: {original_rows}")

    # ---- Remove exact duplicate rows (instruction + input + output all match) ----
    keep_indices = deduplicate(instructions, inputs, outputs)
    unique_rows = len(keep_indices)
    removed_duplicates = original_rows - unique_rows

    print(f"Unique rows after deduplication: {unique_rows}")
    print(f"Removed exact duplicate rows: {removed_duplicates}")

    # Build the clean version from the deduplicated indices, without
    # touching the original dataset object.
    clean_dataset = dataset.select(keep_indices)
    clean_instructions = [instructions[i] for i in keep_indices]
    clean_inputs = [inputs[i] for i in keep_indices]
    clean_outputs = [outputs[i] for i in keep_indices]
    clean_task_types = [get_task_type(instr) for instr in clean_instructions]

    unknown_rows = sum(1 for t in clean_task_types if t == "unknown")
    print(f"Unknown task rows (in deduplicated data): {unknown_rows}")
    print_task_type_counts("Deduplicated dataset", clean_task_types)

    # ---- Build the stratification key: task_type + "::" + output ----
    strat_keys = [
        f"{task_type}::{output}"
        for task_type, output in zip(clean_task_types, clean_outputs)
    ]

    all_indices = list(range(unique_rows))
    train_idx, val_idx, test_idx = stratified_split(all_indices, strat_keys)

    train_dataset = clean_dataset.select(train_idx)
    val_dataset = clean_dataset.select(val_idx)
    test_dataset = clean_dataset.select(test_idx)

    print("\n--- Split sizes ---")
    print(f"Train rows:      {len(train_dataset)}")
    print(f"Validation rows: {len(val_dataset)}")
    print(f"Test rows:       {len(test_dataset)}")

    # ---- Verify: inputs across the three splits must not overlap ----
    verify_no_overlap(train_dataset, val_dataset, test_dataset, unique_rows)

    # ---- task type / label distribution for each split ----
    for name, ds in [("Train", train_dataset), ("Validation", val_dataset), ("Test", test_dataset)]:
        ds_task_types = [get_task_type(instr) for instr in ds["instruction"]]
        print_task_type_counts(name, ds_task_types)
        print_label_distribution(name, [str(x).strip().lower() for x in ds["output"]])

    # ---- Save to disk ----
    print("\n--- Saving splits to disk ---")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_dataset.save_to_disk(str(OUTPUT_DIR / "train"))
    val_dataset.save_to_disk(str(OUTPUT_DIR / "validation"))
    test_dataset.save_to_disk(str(OUTPUT_DIR / "test"))
    print(f"Saved train to:      {OUTPUT_DIR / 'train'}")
    print(f"Saved validation to: {OUTPUT_DIR / 'validation'}")
    print(f"Saved test to:       {OUTPUT_DIR / 'test'}")

    print("\n" + "=" * 80)
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
