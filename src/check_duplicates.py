"""
check_duplicates.py

Analyzes duplicate rows and label conflicts in the FinGPT sentiment dataset.

Usage:
    python src/check_duplicates.py

It is recommended to run this on the server and use tee to save the output
to a file at the same time:
    python src/check_duplicates.py | tee results/duplicate_summary.txt

This dataset contains two tasks at the same time:
    - 3-class: negative / neutral / positive
    - 7-class: strong negative / moderately negative / mildly negative /
               neutral / mildly positive / moderately positive / strong positive
The same input can be labeled positive under the 3-class task and moderately
positive under the 7-class task. That is expected and is not a real label
conflict. This script therefore counts "different labels across tasks"
separately from "different labels within the same task" (a true conflict).

Output includes:
    - total rows / unique exact rows / exact duplicate rows
    - unique inputs / repeated inputs / maximum repetitions
    - 3-class rows / 7-class rows / unknown rows
    - inputs with multiple output labels across all tasks (cross-task, not an error)
    - true within-task conflicting labels (same input + same task type, but
      different output; this is the real conflict)
    - breakdown of 3-class / 7-class / unknown within-task conflicts
    - examples of the most repeated inputs
    - examples of true within-task conflicting labels
"""

from collections import Counter, defaultdict

from datasets import load_from_disk

DATA_PATH = "data/fingpt-sentiment-train"
TOP_N_REPEATED = 10       # Number of most-repeated input examples to print
TOP_N_CONFLICTS = 10      # Number of true within-task conflict examples to print

SEVEN_CLASS_MARKERS = [
    "strong negative",
    "moderately negative",
    "mildly negative",
    "mildly positive",
    "moderately positive",
    "strong positive",
]


def get_task_type(instruction: str) -> str:
    """Determine whether this row belongs to the 3-class or 7-class task, based on the instruction text."""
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
    # Normalize output to lowercase and strip whitespace, so that casing or
    # spacing differences don't create false label mismatches.
    outputs = [str(x).strip().lower() for x in dataset["output"]]
    task_types = [get_task_type(instr) for instr in instructions]

    print("=" * 80)
    print("Duplicate & Conflict Analysis")
    print("=" * 80)
    print(f"Total rows: {total_rows}")

    # ---- exact row duplicates: counted only when instruction + input +
    # output are all identical ----
    exact_rows = list(zip(instructions, inputs, outputs))
    exact_row_counter = Counter(exact_rows)
    unique_exact_rows = len(exact_row_counter)
    exact_duplicate_rows = total_rows - unique_exact_rows

    print("\n--- Exact row duplicates (instruction + input + output all match) ---")
    print(f"Unique exact rows: {unique_exact_rows}")
    print(f"Exact duplicate rows: {exact_duplicate_rows}")

    # ---- input-level duplicates: looks only at the input column ----
    input_counter = Counter(inputs)
    unique_inputs = len(input_counter)
    repeated_inputs = sum(1 for c in input_counter.values() if c > 1)
    max_repetitions = max(input_counter.values()) if input_counter else 0

    print("\n--- Input-level duplicates (ignoring instruction/output) ---")
    print(f"Unique inputs: {unique_inputs}")
    print(f"Repeated inputs (appear more than once): {repeated_inputs}")
    print(f"Maximum number of repetitions for a single input: {max_repetitions}")

    # ---- task type distribution ----
    task_type_counter = Counter(task_types)
    print("\n--- Task type distribution ---")
    print(f"3-class rows: {task_type_counter['3-class']}")
    print(f"7-class rows: {task_type_counter['7-class']}")
    print(f"unknown rows: {task_type_counter['unknown']}")

    # ---- Cross-task: same input, regardless of task type, does output differ ----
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

    # ---- Within the same task: group by (input, task_type) - this is the real conflict ----
    group_to_outputs = defaultdict(list)   # (input, task_type) -> [output, output, ...]
    group_to_rows = defaultdict(list)      # (input, task_type) -> [(instruction, output), ...]
    for instr, inp, out, task_type in zip(instructions, inputs, outputs, task_types):
        key = (inp, task_type)
        group_to_outputs[key].append(out)
        group_to_rows[key].append((instr, out))

    true_conflicts = {
        key: outs for key, outs in group_to_outputs.items() if len(set(outs)) > 1
    }

    # Break down true conflict counts by task type
    true_conflicts_by_task = Counter(task_type for (_, task_type) in true_conflicts.keys())

    print("\n--- True within-task conflicting labels ---")
    print(
        f"True within-task conflicting labels (same input, same task type, "
        f"different output): {len(true_conflicts)}"
    )
    print(f"3-class within-task conflicts: {true_conflicts_by_task['3-class']}")
    print(f"7-class within-task conflicts: {true_conflicts_by_task['7-class']}")
    print(f"unknown within-task conflicts: {true_conflicts_by_task['unknown']}")

    # ---- Examples: most repeated inputs ----
    print(f"\n--- Examples: most repeated inputs (top {TOP_N_REPEATED}) ---")
    for inp, count in input_counter.most_common(TOP_N_REPEATED):
        print("-" * 80)
        print(f"Repetitions: {count}")
        print(f"Input: {inp}")
        label_counts = Counter(o for i, o in zip(inputs, outputs) if i == inp)
        print(f"Output label distribution: {dict(label_counts)}")

    # ---- Examples: true within-task label conflicts ----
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
