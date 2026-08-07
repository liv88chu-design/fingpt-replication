# Commands — FinGPT QLoRA Experiment (2026-08-06)

Exact commands used to produce this experiment's artifacts. All commands were
run from the repository root (`/home/<user>/projects/fingpt-replication`)
with the project virtualenv activated (`source .venv/bin/activate`).

## 1. Training

Full QLoRA fine-tuning run that produced
`checkpoints/llama2_7b_qlora_clean/final_adapter`. Output was captured to
`full_training.log` (copied into this experiment directory).

```bash
CUDA_VISIBLE_DEVICES=0 python src/train_qlora.py
```

All training arguments were left at their `src/train_qlora.py` defaults
(recorded verbatim in `checkpoints/llama2_7b_qlora_clean/run_config.json`,
and summarized in `EXPERIMENT_SUMMARY.md`):

- `--model-id meta-llama/Llama-2-7b-chat-hf`
- `--train-path data/splits_clean/train`
- `--validation-path data/splits_clean/validation`
- `--output-dir checkpoints/llama2_7b_qlora_clean`
- `--max-length 512`
- `--num-train-epochs 2.0`
- `--learning-rate 1e-4`
- `--weight-decay 0.01`
- `--warmup-ratio 0.03`
- `--per-device-train-batch-size 4`
- `--per-device-eval-batch-size 16`
- `--gradient-accumulation-steps 4`
- `--lora-r 8`
- `--lora-alpha 32`
- `--lora-dropout 0.1`
- `--seed 42`

The test split (`data/splits_clean/test`) was never loaded or referenced by
`train_qlora.py`.

## 2. Test evaluation smoke test (50 examples)

Preliminary check before the full evaluation. Output: `results/test_evaluation_smoke/`
(not copied into this experiment directory; the full run below supersedes it).

```bash
CUDA_VISIBLE_DEVICES=0 python src/evaluate_qlora.py \
  --model-id meta-llama/Llama-2-7b-chat-hf \
  --adapter-path checkpoints/llama2_7b_qlora_clean/final_adapter \
  --test-path data/splits_clean/test \
  --output-dir results/test_evaluation_smoke \
  --limit 50
```

## 3. Full test evaluation (3,024 examples)

Output: `results/test_evaluation/` (copied into
`test_evaluation/` in this experiment directory).

```bash
CUDA_VISIBLE_DEVICES=0 python src/evaluate_qlora.py \
  --model-id meta-llama/Llama-2-7b-chat-hf \
  --adapter-path checkpoints/llama2_7b_qlora_clean/final_adapter \
  --test-path data/splits_clean/test \
  --output-dir results/test_evaluation
```

Both evaluation runs used greedy decoding (`--max-new-tokens 8`,
`--batch-size 8`, default `--max-length 512`) and only read the base model
and adapter — neither run trained, modified, or overwrote any model weights.

## GPU selection procedure (both evaluation runs)

Before each run, GPU state was checked with:

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid,process_name --format=csv
```

`CUDA_VISIBLE_DEVICES` was set to the GPU index confirmed idle (0%
utilization, no listed compute processes) immediately beforehand. GPU 0 was
idle and selected for both runs; GPU 1 was left untouched.

## Adapter integrity verification

SHA-256 checksums of every file in
`checkpoints/llama2_7b_qlora_clean/final_adapter/` were captured before and
after the full evaluation run and diffed (empty diff = unchanged):

```bash
find checkpoints/llama2_7b_qlora_clean/final_adapter -type f -exec sha256sum {} \; | sort -k2
```

See `adapter_sha256.txt` in this directory for the checksum recorded for this
experiment.
