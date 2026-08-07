# FinGPT Sentiment Classification with Llama 2 and QLoRA

This project fine-tunes `meta-llama/Llama-2-7b-chat-hf` for financial sentiment classification using 4-bit QLoRA.

The project includes data validation, duplicate removal, train-validation-test splitting, QLoRA training, and evaluation on a held-out test set.

## Project Overview

The model performs two financial sentiment tasks:

- **3-class classification:** negative, neutral, positive
- **7-class classification:** strong negative, moderately negative, mildly negative, neutral, mildly positive, moderately positive, strong positive

The test split was not used during training or model selection.

## Dataset Preparation

The original dataset contained 76,772 rows.

After removing exact duplicate examples:

- Unique examples: 30,232
- Removed duplicates: 46,540
- Unknown task rows: 0

The cleaned dataset was divided into:

| Split      | Examples |
| ---------- | -------: |
| Train      |   24,185 |
| Validation |    3,023 |
| Test       |    3,024 |

Input-overlap checks confirmed that the same input did not appear across different splits.

## Model and Training Method

- Base model: `meta-llama/Llama-2-7b-chat-hf`
- Fine-tuning method: QLoRA
- Quantization: 4-bit NF4
- Double quantization: Enabled
- Compute dtype: BF16
- LoRA target modules: All linear layers
- LoRA rank: 8
- LoRA alpha: 32
- LoRA dropout: 0.1
- Maximum sequence length: 512
- Epochs: 2
- Learning rate: `1e-4`
- Per-device training batch size: 4
- Gradient accumulation steps: 4
- Effective batch size: 16
- Per-device evaluation batch size: 16
- Random seed: 42

The training run completed 3,024 optimizer steps.

## Training Results

| Metric                |  Result |
| --------------------- | ------: |
| Training runtime      | 1:04:33 |
| Final training loss   |  0.2003 |
| Final validation loss |  0.2051 |
| Exit code             |       0 |

The final LoRA adapter was saved separately from this repository.

## Test Results

### 3-Class Financial Sentiment

The 3-class test set contained 1,406 examples.

| Metric              | Result |
| ------------------- | -----: |
| Accuracy            | 90.11% |
| Macro precision     | 87.98% |
| Macro recall        | 90.41% |
| Macro F1            | 89.08% |
| Weighted F1         | 90.19% |
| Invalid predictions |      0 |

Per-class F1 scores:

| Class    |     F1 |
| -------- | -----: |
| Negative | 87.78% |
| Neutral  | 91.91% |
| Positive | 87.53% |

### 7-Class Financial Sentiment

The 7-class test set contained 1,618 examples.

| Metric              | Result |
| ------------------- | -----: |
| Accuracy            | 63.97% |
| Macro precision     | 42.51% |
| Macro recall        | 41.40% |
| Macro F1            | 41.11% |
| Weighted F1         | 60.97% |
| Invalid predictions |      0 |

Per-class F1 scores:

| Class               |     F1 |
| ------------------- | -----: |
| Strong negative     |  0.00% |
| Moderately negative | 72.51% |
| Mildly negative     | 48.69% |
| Neutral             | 56.83% |
| Mildly positive     | 33.16% |
| Moderately positive | 76.58% |
| Strong positive     |  0.00% |

## Main Findings

1. The fine-tuned model performed well on broad 3-class financial sentiment classification.
2. The more detailed 7-class task was substantially more difficult.
3. The model performed best on moderately negative and moderately positive examples.
4. The model never predicted the rare strong negative or strong positive labels.
5. Extreme examples were generally classified as the neighboring moderate class.
6. All 3,024 test generations were parsed successfully into valid labels.

The weak performance on the extreme classes may be related to class imbalance. However, additional experiments using training and validation data would be needed to determine the exact cause.

## Important Interpretation

These results show the performance of the QLoRA-trained model.

A baseline evaluation of the original Llama 2 model has not yet been completed. Therefore, this project does not yet claim how much QLoRA improved performance compared with the original base model.

## Repository Structure

```text
FinGPT/
├── configs/
├── notebooks/
├── results/
│   └── experiment_2026-08-06/
│       ├── EXPERIMENT_SUMMARY.md
│       ├── COMMANDS.md
│       ├── environment.txt
│       ├── adapter_sha256.txt
│       └── test_evaluation/
├── src/
│   ├── check_duplicates.py
│   ├── inspect_dataset.py
│   ├── prepare_splits.py
│   ├── train_qlora.py
│   └── evaluate_qlora.py
├── .gitignore
└── README.md
```

## Main Scripts

- `src/check_duplicates.py`: checks duplicate examples in the dataset
- `src/prepare_splits.py`: prepares clean train, validation, and test splits
- `src/inspect_dataset.py`: inspects dataset structure and examples
- `src/train_qlora.py`: performs 4-bit QLoRA fine-tuning
- `src/evaluate_qlora.py`: evaluates the trained LoRA adapter

## Full Training Command

```bash
CUDA_VISIBLE_DEVICES=0 python src/train_qlora.py \
  --model-id meta-llama/Llama-2-7b-chat-hf \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 4 \
  --per-device-eval-batch-size 16
```

## Test Evaluation Command

```bash
CUDA_VISIBLE_DEVICES=0 python src/evaluate_qlora.py \
  --model-id meta-llama/Llama-2-7b-chat-hf \
  --adapter-path checkpoints/llama2_7b_qlora_clean/final_adapter \
  --test-path data/splits_clean/test \
  --output-dir results/test_evaluation
```

## Reproducibility

The experiment record includes:

- Exact training and evaluation commands
- Python package versions
- PyTorch and CUDA environment information
- GPU information
- Training and evaluation metrics
- Confusion matrices
- SHA-256 hashes of the final adapter files

See:

```text
results/experiment_2026-08-06/
```

## Files Not Included

The following files are intentionally excluded from GitHub:

- Llama 2 base-model weights
- Hugging Face model cache
- Python virtual environment
- Training checkpoints
- LoRA adapter weights
- Raw test predictions containing dataset text
- Full training and evaluation logs
- Cleaned dataset files

The base model must be obtained separately from Hugging Face. Access to Llama 2 may require accepting Meta's model license.

## Limitations

- The extreme 7-class labels contain very few examples.
- The original Llama 2 baseline has not yet been evaluated.
- The test set should not be repeatedly used for hyperparameter tuning.
- The results only measure financial sentiment classification and do not demonstrate general financial knowledge.

## Next Steps

- Evaluate the original Llama 2 model as a baseline
- Compare the base and fine-tuned models using identical evaluation settings
- Analyze training-set class imbalance
- Explore rare-class improvements using only training and validation data
- Store the LoRA adapter separately using local backup, Git LFS, or Hugging Face Hub
