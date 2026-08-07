# FinGPT QLoRA Experiment Summary — 2026-08-06

Reproducible record of a completed QLoRA fine-tuning run and its held-out
test evaluation. This document is a record only — no training, evaluation,
or adapter modification was performed while creating it.

## 1. Base model and QLoRA configuration

| Setting | Value |
|---|---|
| Base model | `meta-llama/Llama-2-7b-chat-hf` |
| Quantization | 4-bit NF4, double quantization, bf16 compute dtype |
| PEFT method | LoRA (`peft.LoraConfig`, `TaskType.CAUSAL_LM`) |
| LoRA rank (`r`) | 8 |
| LoRA alpha | 32 |
| LoRA dropout | 0.1 |
| LoRA target modules | `all-linear` (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj) |
| LoRA bias | none |
| Trainable parameters | 19,988,480 / 6,758,404,096 total (0.2958%) |
| Gradient checkpointing | enabled |
| Prompt format | `Instruction: {instruction}\nInput: {input}\nAnswer:` (loss masked on prompt tokens, computed only on the answer + EOS) |

## 2. Dataset sizes

| Split | Rows | Used by |
|---|---|---|
| Train | 24,185 | `src/train_qlora.py` |
| Validation | 3,023 | `src/train_qlora.py` (in-training eval, best-checkpoint selection) |
| Test | 3,024 | `src/evaluate_qlora.py` only — never seen during training |

Test split composition: 1,011 tweet examples (3-class) + 395 news examples
(3-class) = 1,406 3-class examples; 1,618 news examples (7-class).

## 3. Full training hyperparameters

Source: `checkpoints/llama2_7b_qlora_clean/run_config.json`.

| Hyperparameter | Value |
|---|---|
| Epochs | 2.0 |
| Learning rate | 1e-4 |
| LR scheduler | cosine |
| Weight decay | 0.01 |
| Warmup ratio | 0.03 |
| Per-device train batch size | 4 |
| Per-device eval batch size | 16 |
| Gradient accumulation steps | 4 |
| Effective train batch size | 16 (4 × 4) |
| Max sequence length | 512 |
| Optimizer | adamw_torch |
| Precision | bf16 (GPU supports bf16) |
| Seed | 42 |
| Eval strategy | steps, every 200 steps |
| Save strategy | steps, every 200 steps, `save_total_limit=2` |
| Load best model at end | true, `metric_for_best_model=eval_loss` (lower is better) |

## 4. Training runtime, train loss, validation loss

Source: `checkpoints/llama2_7b_qlora_clean/all_results.json` /
`train_results.json` / `validation_results.json`.

| Metric | Value |
|---|---|
| Training runtime | 3,873.17 s (≈ 64.6 minutes) |
| Train samples/sec | 12.49 |
| Train steps/sec | 0.781 |
| Final train loss | 0.2003 |
| Final validation loss | 0.2051 |
| Eval runtime (final validation pass) | 48.84 s |
| Epochs completed | 2.0 |
| GPU used for training | GPU 0, NVIDIA GeForce RTX 5090 (30.85 GiB free / 31.37 GiB total before load) |

Full step-by-step logs: `full_training.log` (copied into this directory) and
`checkpoints/llama2_7b_qlora_clean/trainer_state.json` (not copied; still at
its original location).

## 5. Test evaluation: 3-class task

Source: `test_evaluation/metrics_3class.json`, `test_evaluation/summary.txt`.
1,406 examples (1,011 tweet + 395 news, all using label set
`{negative, neutral, positive}`).

| Metric | Value |
|---|---|
| Accuracy | 0.9011 |
| Macro precision | 0.8798 |
| Macro recall | 0.9041 |
| Macro F1 | 0.8908 |
| Weighted F1 | 0.9019 |
| Invalid predictions | 0 |

Per-class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.8622 | 0.8940 | 0.8778 | 217 |
| neutral | 0.9470 | 0.8929 | 0.9191 | 840 |
| positive | 0.8303 | 0.9255 | 0.8753 | 349 |

## 6. Test evaluation: 7-class task

Source: `test_evaluation/metrics_7class.json`, `test_evaluation/summary.txt`.
1,618 examples (news, label set
`{strong negative, moderately negative, mildly negative, neutral,
mildly positive, moderately positive, strong positive}`).

| Metric | Value |
|---|---|
| Accuracy | 0.6397 |
| Macro precision | 0.4251 |
| Macro recall | 0.4140 |
| Macro F1 | 0.4111 |
| Weighted F1 | 0.6097 |
| Invalid predictions | 0 |

Per-class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| strong negative | 0.0000 | 0.0000 | 0.0000 | 21 |
| moderately negative | 0.6575 | 0.8081 | 0.7251 | 297 |
| mildly negative | 0.5439 | 0.4408 | 0.4869 | 211 |
| neutral | 0.6118 | 0.5306 | 0.5683 | 196 |
| mildly positive | 0.4745 | 0.2549 | 0.3316 | 255 |
| moderately positive | 0.6877 | 0.8639 | 0.7658 | 617 |
| strong positive | 0.0000 | 0.0000 | 0.0000 | 21 |

## 7. Key finding: extreme classes never predicted

Across all 1,618 seven-class test examples, the model **never once predicted
`strong negative` or `strong positive`** — both columns are all-zero in
`test_evaluation/confusion_matrix_7class.csv`. All 21 true `strong negative`
examples and all 21 true `strong positive` examples were misclassified into
a neighboring class (`moderately negative`/`mildly negative`/`neutral` for
the former; `moderately positive`/`neutral` for the latter). This gives both
extreme classes 0.0 precision, recall, and F1, and is the dominant driver of
the 7-class task's much lower macro metrics relative to the 3-class task.
Likely cause: the two extreme classes are rare in training (21 examples each
in test; almost certainly similarly rare in train), so the model has learned
to default to the adjacent, much more frequent "moderately" label.

## 8. Invalid prediction count

**0 invalid/unparsable predictions** across all 3,024 test examples (0 in
the 3-class subset, 0 in the 7-class subset). Every greedy generation
matched a valid label string from its example's own instruction-defined
label set.

## 9. Limitations

- **Greedy decoding only.** All test predictions used greedy decoding
  (`do_sample=False, num_beams=1`, `max_new_tokens=8`). No sampling-based
  variance or beam-search comparison was measured.
- **7-class extreme-label collapse.** `strong negative` and `strong
  positive` are never predicted (Section 7). The reported 7-class macro
  metrics are pulled down substantially by these two always-zero classes;
  weighted F1 (0.6097) is a more representative summary of "typical" example
  performance than macro F1 (0.4111) given this class-imbalance-driven
  failure mode.
- **Class imbalance in the 7-class test set.** Support ranges from 21
  (`strong negative`/`strong positive`) to 617 (`moderately positive`) — an
  ~29× imbalance — so per-class metrics for the smallest classes are based
  on very few examples and are noisy.
- **Single training run, single seed.** Results reflect one training run
  (`seed=42`); no repeated-seed variance estimate exists.
- **Label parsing relies on substring matching as a fallback.** Exact-match
  is tried first; substring matching (longest label first) is the fallback
  for cases where the model emits extra text around the label. This worked
  cleanly here (0 invalid predictions), but was not stress-tested against
  adversarial or unusually verbose generations.
- **No external/OOD test set.** Evaluation is confined to
  `data/splits_clean/test`, drawn from the same source distribution as
  train/validation; no distribution-shift or generalization check was
  performed.

## 10. Recommended next steps

1. **Address the 7-class extreme-label collapse**: consider class-weighted
   loss, oversampling `strong negative`/`strong positive` examples in
   training, or examining whether these examples are simply too rare/noisy
   in the source data to learn reliably.
2. **Report weighted F1 alongside macro F1** for the 7-class task in any
   downstream comparison, given how much the two zero-support-behavior
   classes distort the macro average.
3. **Re-run evaluation with sampling** (e.g., temperature 0.7, multiple
   samples per example) to check whether greedy decoding is systematically
   suppressing the extreme labels or whether the model assigns them near-zero
   probability regardless of decoding strategy.
4. **Confusion-matrix-driven error analysis** on the 7-class `mildly
   positive` class specifically (precision 0.47, recall 0.25, F1 0.33 — the
   weakest non-zero class) to understand whether it is being systematically
   absorbed into `moderately positive`.
5. **Consider a second, independently-seeded training run** to establish
   variance bounds on the reported metrics before treating any single
   number here as a precise estimate.

No hyperparameters were changed and no retraining was triggered by any of
the above findings — this document is a report only, per the request that
produced it.

## Contents of this experiment directory

```
results/experiment_2026-08-06/
├── EXPERIMENT_SUMMARY.md      (this file)
├── COMMANDS.md                exact training/evaluation commands
├── environment.txt            OS, Python, PyTorch/CUDA/GPU, full pip freeze
├── adapter_sha256.txt         SHA-256 checksums of final_adapter/ contents
├── full_training.log          full stdout/stderr from src/train_qlora.py
├── src/
│   ├── train_qlora.py         copy of the training script as run
│   └── evaluate_qlora.py      copy of the evaluation script as run
└── test_evaluation/           copy of results/test_evaluation/
    ├── predictions.csv
    ├── metrics_3class.json
    ├── metrics_7class.json
    ├── confusion_matrix_3class.csv
    ├── confusion_matrix_7class.csv
    ├── summary.txt
    ├── eval_run_config.json
    ├── run.log
    └── exit_code.txt
```

## Source-of-truth locations (not copied, still canonical)

- Trained adapter: `checkpoints/llama2_7b_qlora_clean/final_adapter/`
- Training run config: `checkpoints/llama2_7b_qlora_clean/run_config.json`
- Trainer state / step logs: `checkpoints/llama2_7b_qlora_clean/trainer_state.json`
- Datasets: `data/splits_clean/{train,validation,test}`
