"""
prepare_splits.py

為 FinGPT sentiment dataset 建立沒有 duplicate leakage 的
clean train / validation / test split。

用途：
    python src/prepare_splits.py

建議在 server 上執行，並用 tee 把輸出同時存成檔案：
    python src/prepare_splits.py | tee results/split_summary.txt

流程：
    1. 讀取原始 dataset（不修改原始資料，只衍生出新的物件）。
    2. 清理欄位（instruction/input strip；output strip + lower）。
    3. 用 check_duplicates.py 的 get_task_type() 判斷 3-class / 7-class / unknown。
    4. 依 (instruction, input, output) 三欄完全相同去除重複列。
    5. 用 "task_type::output" 當作 stratification key，分層切成
       train 80% / validation 10% / test 10%。
    6. 存到 data/splits_clean/{train,validation,test}。
    7. 驗證三個 split 的 input 彼此沒有交集（避免 leakage），
       總數等於去重後的資料數；驗證失敗直接 raise error，不安靜略過。

輸出結果只印到 terminal，不在程式內建立 summary 檔案。
"""

import sys
from collections import Counter
from pathlib import Path

from datasets import Dataset
from datasets import load_from_disk
from sklearn.model_selection import train_test_split

# check_duplicates.py 跟本檔案在同一個 src/ 目錄下，
# Python 執行腳本時會自動把腳本所在目錄加進 sys.path，
# 所以這裡可以直接 import，不需要額外處理路徑。
from check_duplicates import get_task_type

DATA_PATH = "data/fingpt-sentiment-train"
OUTPUT_DIR = Path("data/splits_clean")

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
RANDOM_STATE = 42


def load_and_clean_dataset(path: str):
    """讀取原始 dataset，並回傳清理過的欄位（不修改原始 dataset 物件）。"""
    try:
        dataset = load_from_disk(path)
    except Exception as exc:
        raise RuntimeError(
            f"無法從 '{path}' 讀取 dataset，請確認路徑是否正確、"
            f"是否已用 datasets.save_to_disk() 存過。原始錯誤：{exc}"
        ) from exc

    required_columns = {"instruction", "input", "output"}
    missing = required_columns - set(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset 缺少必要欄位：{missing}")

    instructions = [str(x).strip() for x in dataset["instruction"]]
    inputs = [str(x).strip() for x in dataset["input"]]
    outputs = [str(x).strip().lower() for x in dataset["output"]]

    return dataset, instructions, inputs, outputs


def deduplicate(instructions, inputs, outputs):
    """依 (instruction, input, output) 三欄完全相同去除重複列，保留第一次出現的那一列。"""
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
    對 indices 做兩階段分層切分：
        1. train (80%) vs temp (20%)
        2. temp 再對半分成 validation (10%) / test (10%)
    兩次都使用 stratification，確保各 split 的 task_type/label 比例相近。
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
            "第一階段分層切分失敗，通常代表某個 stratification key "
            "（task_type::output 組合）出現次數太少（< 2），"
            f"無法同時分配到 train 和 temp。原始錯誤：{exc}"
        ) from exc

    # 用 dict 建立 index -> strat_key 的對應，避免用 list.index() 做 O(n^2) 查找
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
            "第二階段分層切分失敗，通常代表某個 stratification key "
            "在 temp 集合裡出現次數太少（< 2），無法平分成 validation/test。"
            f"原始錯誤：{exc}"
        ) from exc

    return train_idx, val_idx, test_idx


def verify_no_overlap(train_ds, val_ds, test_ds, expected_total: int):
    """驗證三個 split 之間沒有 input overlap，且總數等於去重後的資料數。"""
    train_inputs = set(train_ds["input"])
    val_inputs = set(val_ds["input"])
    test_inputs = set(test_ds["input"])

    overlap_train_val = train_inputs & val_inputs
    overlap_train_test = train_inputs & test_inputs
    overlap_val_test = val_inputs & test_inputs

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise RuntimeError(
            "偵測到 input overlap，split 之間有 data leakage！\n"
            f"  train ∩ validation: {len(overlap_train_val)} 筆\n"
            f"  train ∩ test:       {len(overlap_train_test)} 筆\n"
            f"  validation ∩ test:  {len(overlap_val_test)} 筆"
        )

    total = len(train_ds) + len(val_ds) + len(test_ds)
    if total != expected_total:
        raise RuntimeError(
            f"Split 總數 ({total}) 與去重後的資料數 ({expected_total}) 不一致！"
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

    # ---- 去除完全重複的列（instruction + input + output 三欄都相同）----
    keep_indices = deduplicate(instructions, inputs, outputs)
    unique_rows = len(keep_indices)
    removed_duplicates = original_rows - unique_rows

    print(f"Unique rows after deduplication: {unique_rows}")
    print(f"Removed exact duplicate rows: {removed_duplicates}")

    # 用去重後的 index 建立乾淨版本，不動到原始 dataset 物件
    clean_dataset = dataset.select(keep_indices)
    clean_instructions = [instructions[i] for i in keep_indices]
    clean_inputs = [inputs[i] for i in keep_indices]
    clean_outputs = [outputs[i] for i in keep_indices]
    clean_task_types = [get_task_type(instr) for instr in clean_instructions]

    unknown_rows = sum(1 for t in clean_task_types if t == "unknown")
    print(f"Unknown task rows (in deduplicated data): {unknown_rows}")
    print_task_type_counts("Deduplicated dataset", clean_task_types)

    # ---- 建立 stratification key：task_type + "::" + output ----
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

    # ---- 驗證：三個 split 的 input 之間不可以有交集 ----
    verify_no_overlap(train_dataset, val_dataset, test_dataset, unique_rows)

    # ---- 每個 split 的 task type / label distribution ----
    for name, ds in [("Train", train_dataset), ("Validation", val_dataset), ("Test", test_dataset)]:
        ds_task_types = [get_task_type(instr) for instr in ds["instruction"]]
        print_task_type_counts(name, ds_task_types)
        print_label_distribution(name, [str(x).strip().lower() for x in ds["output"]])

    # ---- 存檔 ----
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
