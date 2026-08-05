"""
check_duplicates.py

分析 FinGPT sentiment dataset 的重複與標籤衝突情形。

用途：
    python src/check_duplicates.py

建議在 server 上執行，並用 tee 把輸出同時存成檔案：
    python src/check_duplicates.py | tee results/duplicate_summary.txt

這份 dataset 同時包含兩種任務：
    - 3-class：negative / neutral / positive
    - 7-class：strong negative / moderately negative / mildly negative /
               neutral / mildly positive / moderately positive / strong positive
同一個 input 在 3-class 任務被標 positive、在 7-class 任務被標
moderately positive，這是合理的、不算真正的標籤衝突。
因此本程式把「跨任務標籤不同」與「同一任務內標籤不同（真正衝突）」分開統計。

輸出內容：
    - total rows / unique exact rows / exact duplicate rows
    - unique inputs / repeated inputs / maximum repetitions
    - 3-class rows / 7-class rows / unknown rows
    - inputs with multiple output labels across all tasks（跨任務，不代表錯誤）
    - true within-task conflicting labels（同 input + 同 task type，但 output 不同，才是真衝突）
    - 3-class / 7-class / unknown within-task conflicts 的細分
    - examples of the most repeated inputs
    - examples of true within-task conflicting labels
"""

from collections import Counter, defaultdict

from datasets import load_from_disk

DATA_PATH = "data/fingpt-sentiment-train"
TOP_N_REPEATED = 10       # 印出最重複的 input 範例數量
TOP_N_CONFLICTS = 10      # 印出的 true within-task conflict 範例數量

SEVEN_CLASS_MARKERS = [
    "strong negative",
    "moderately negative",
    "mildly negative",
    "mildly positive",
    "moderately positive",
    "strong positive",
]


def get_task_type(instruction: str) -> str:
    """依 instruction 文字判斷這一列屬於 3-class 還是 7-class 任務。"""
    instr = str(instruction).strip().lower()

    if any(marker in instr for marker in SEVEN_CLASS_MARKERS):
        return "7-class"

    if "negative" in instr and "neutral" in instr and "positive" in instr:
        return "3-class"

    return "unknown"


def main():
    dataset = load_from_disk(DATA_PATH)
    total_rows = len(dataset)

    instructions = [str(x).strip() for x in dataset["instruction"]]
    inputs = [str(x).strip() for x in dataset["input"]]
    # output 統一小寫、去空白，避免大小寫/空格造成假的標籤差異
    outputs = [str(x).strip().lower() for x in dataset["output"]]
    task_types = [get_task_type(instr) for instr in instructions]

    print("=" * 80)
    print("Duplicate & Conflict Analysis")
    print("=" * 80)
    print(f"Total rows: {total_rows}")

    # ---- exact row duplicates：instruction + input + output 三欄完全相同才算 ----
    exact_rows = list(zip(instructions, inputs, outputs))
    exact_row_counter = Counter(exact_rows)
    unique_exact_rows = len(exact_row_counter)
    exact_duplicate_rows = total_rows - unique_exact_rows

    print("\n--- Exact row duplicates (instruction + input + output all match) ---")
    print(f"Unique exact rows: {unique_exact_rows}")
    print(f"Exact duplicate rows: {exact_duplicate_rows}")

    # ---- input-level duplicates：只看 input 欄位 ----
    input_counter = Counter(inputs)
    unique_inputs = len(input_counter)
    repeated_inputs = sum(1 for c in input_counter.values() if c > 1)
    max_repetitions = max(input_counter.values()) if input_counter else 0

    print("\n--- Input-level duplicates (ignoring instruction/output) ---")
    print(f"Unique inputs: {unique_inputs}")
    print(f"Repeated inputs (appear more than once): {repeated_inputs}")
    print(f"Maximum number of repetitions for a single input: {max_repetitions}")

    # ---- task type 分佈 ----
    task_type_counter = Counter(task_types)
    print("\n--- Task type distribution ---")
    print(f"3-class rows: {task_type_counter['3-class']}")
    print(f"7-class rows: {task_type_counter['7-class']}")
    print(f"unknown rows: {task_type_counter['unknown']}")

    # ---- 跨任務：同一個 input，不管 task type，output 是否不同 ----
    input_to_outputs_all_tasks = defaultdict(set)
    for inp, out in zip(inputs, outputs):
        input_to_outputs_all_tasks[inp].add(out)

    multi_label_inputs_all_tasks = {
        inp: outs for inp, outs in input_to_outputs_all_tasks.items() if len(outs) > 1
    }

    print("\n--- Cross-task label differences (not necessarily errors) ---")
    print(
        f"Inputs with multiple output labels across all tasks: "
        f"{len(multi_label_inputs_all_tasks)}"
    )

    # ---- 同任務內：(input, task_type) 分組，這才是真正的衝突 ----
    group_to_outputs = defaultdict(list)   # (input, task_type) -> [output, output, ...]
    group_to_rows = defaultdict(list)      # (input, task_type) -> [(instruction, output), ...]
    for instr, inp, out, task_type in zip(instructions, inputs, outputs, task_types):
        key = (inp, task_type)
        group_to_outputs[key].append(out)
        group_to_rows[key].append((instr, out))

    true_conflicts = {
        key: outs for key, outs in group_to_outputs.items() if len(set(outs)) > 1
    }

    # 依 task type 細分真衝突數量
    true_conflicts_by_task = Counter(task_type for (_, task_type) in true_conflicts.keys())

    print("\n--- True within-task conflicting labels ---")
    print(
        f"True within-task conflicting labels (same input, same task type, "
        f"different output): {len(true_conflicts)}"
    )
    print(f"3-class within-task conflicts: {true_conflicts_by_task['3-class']}")
    print(f"7-class within-task conflicts: {true_conflicts_by_task['7-class']}")
    print(f"unknown within-task conflicts: {true_conflicts_by_task['unknown']}")

    # ---- 範例：最重複的 input ----
    print(f"\n--- Examples: most repeated inputs (top {TOP_N_REPEATED}) ---")
    for inp, count in input_counter.most_common(TOP_N_REPEATED):
        print("-" * 80)
        print(f"Repetitions: {count}")
        print(f"Input: {inp}")
        label_counts = Counter(o for i, o in zip(inputs, outputs) if i == inp)
        print(f"Output label distribution: {dict(label_counts)}")

    # ---- 範例：真正的 within-task 標籤衝突 ----
    print(f"\n--- Examples: true within-task conflicting labels (up to {TOP_N_CONFLICTS}) ---")
    for (inp, task_type), outs in list(true_conflicts.items())[:TOP_N_CONFLICTS]:
        print("-" * 80)
        print(f"Task type: {task_type}")
        print(f"Input: {inp}")
        label_counts = Counter(outs)
        print(f"Output label distribution: {dict(label_counts)}")
        for instr, out in group_to_rows[(inp, task_type)]:
            print(f"  Instruction: {instr}")
            print(f"  Output: {out}")

    print("\n" + "=" * 80)
    print("Done.")


if __name__ == "__main__":
    main()
