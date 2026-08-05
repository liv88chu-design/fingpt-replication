from collections import Counter
from datasets import load_from_disk

DATA_PATH = "data/fingpt-sentiment-train"

dataset = load_from_disk(DATA_PATH)

print("Total rows:", len(dataset))
print("Columns:", dataset.column_names)

labels = [str(x).strip().lower() for x in dataset["output"]]

print("\nLabel distribution:")
for label, count in Counter(labels).most_common():
    print(f"{label:25s} {count:6d} ({count / len(dataset):.2%})")

inputs = [str(x).strip() for x in dataset["input"]]
unique_inputs = len(set(inputs))

print("\nDuplicate check:")
print("Unique inputs:", unique_inputs)
print("Duplicate rows:", len(inputs) - unique_inputs)

print("\nFirst 3 examples:")
for i in range(3):
    print("-" * 80)
    print("Instruction:", dataset[i]["instruction"])
    print("Input:", dataset[i]["input"])
    print("Output:", dataset[i]["output"])
