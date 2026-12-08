# Fine-tuned Whisper baseline

Fine-tune `openai/whisper-large-v3` on the same data as the Dual-Fusion model, then score it on the
same frozen test manifests. This gives a trained-vs-trained comparison instead of Dual-Fusion against
zero-shot Whisper.

Run everything from the repo root, on the remote GPU box, in the `nemo2` env.

| File | Purpose |
| --- | --- |
| `whisper_ft/train.py` | training entrypoint (also merges LoRA checkpoints) |
| `whisper_ft/collator.py` | batch builder: first 30 s of audio, log-mel padded to 30 s, Whisper labels |
| `whisper_ft/check_data.py` | pre-flight check: resolves manifests, blacklists, audio paths and the model cache like training does |
| `whisper_ft/SPACE.md`, `whisper_ft/requirements-space.txt` | running it on the B300 notebooks (space) |
| `evaluations/run_whisper_ft_eval.sh` | decode the fine-tuned model and compare it with the other systems |
| `tests/test_whisper_ft.py` | CPU-only tests |

## 1. Before you start

- `HF_TOKEN` and `WANDB_API_KEY` are set in the environment.
- You know the Dual-Fusion run you compare against: its `--exp`, `--datasets` and `--filters`.
  The datasets are in the run directory name, e.g. `.../['common_voice', 'fleurs', ...]@Aug31_12-08`.
- `config/my_config_exp{N}.yaml` for that `--exp` exists on the remote.
- The blacklists for every requested filter exist
  (`bad_folder/{dataset}/{split}/bad_by_{filter}.csv`); otherwise data loading calls `exit()`.
- `main_args.splitting` is `false` in the config, so the ranks do not rewrite the split files.
- For the dataocean/datatang sets, `manifests/` holds `hungarian_{train,validation,test}_{split_type}.json`,
  or all three of `hungarian_{train,validation,test}.json`.
  These sets keep the clips of all three splits in one `hungarian_train_clips/` folder, so the split
  manifests are the only thing that keeps test audio out of training. If they are missing, the splitter
  either drops the dataset or trains on the unsplit `hungarian.json`, which includes the validation and
  test clips.

`python whisper_ft/check_data.py --exp 2 --datasets ... --filters ...` checks all of this in seconds.

## 2. Train

```bash
torchrun --standalone --nproc_per_node=4 whisper_ft/train.py --exp 2 --train full \
    --datasets common_voice fleurs massive voxpopuli yodas \
    --filters duration length text
```

Use exactly the `--exp`, `--datasets` and `--filters` of the Dual-Fusion run. The data then comes from
the same `make_data_module` call: same splits, blacklists, text normalization, interleaving and
validation subsample size (`--iters`, default 800 per dataset).

### What to train (`--train`)

| Mode | Trains | Use it for |
| --- | --- | --- |
| `full` | all weights | the main baseline (strongest) |
| `decoder` | decoder only, encoder frozen | Whisper decoder vs. LLM decoder on the same frozen encoder |
| `lora` | LoRA adapters on encoder and decoder | when memory is tight; merged into plain weights on export |

Memory: full fine-tuning of large-v3 needs roughly 25 GB for weights, gradients and AdamW state
alone (an estimate, not measured). On 24 GB GPUs use `decoder` or `lora`.
`--gradient_checkpointing true` reduces activation memory only, at some cost in speed.

### Defaults taken from the Dual-Fusion config

These come from `dual_fuse_args` of `--exp`, so both systems get the same budget. The effective batch
(per-device batch × accumulation × GPUs) is kept equal to the Dual-Fusion run's on any number of GPUs
(`--reference_gpus`); the log prints `effective_batch_size`.

- `training_args`: batch size, gradient accumulation, `max_steps`, warmup, scheduler, weight decay,
  eval/save steps, `save_total_limit`, eval batch size, dataloader workers
- `early_stopping_patience`, `spec_augment`, `normalize`, `interleave_temperature`, `randomize`,
  `lora_r`, `lora_lr`

The best checkpoint is chosen on validation `eval_wer`, as in Dual-Fusion training.

### Flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model_name` | `openai/whisper-large-v3` | base model |
| `--lr` | 1e-5 (`full`, `decoder`), config `lora_lr` (`lora`) | learning rate |
| `--lora_r` | config `lora_r` | LoRA rank |
| `--precision` | `bf16` | `bf16`, `fp16` or `fp32` |
| `--gradient_checkpointing` | `false` | trade speed for memory |
| `--max_steps`, `--gradient_accumulation_steps` | config value | override the shared budget (this makes the comparison less matched) |
| `--per_device_train_batch_size` | config value | per-GPU batch; the accumulation then follows (see below), so the effective batch stays matched |
| `--reference_gpus` | 4 | GPUs of the Dual-Fusion run: the gradient accumulation is set so that per-device batch × accumulation × GPUs equals that run's (2 GPUs: accumulation doubles) |
| `--per_device_eval_batch_size` | config value | any value; inputs are always 30 s, so it only changes speed |
| `--eval_steps` | config value | evaluation (and checkpoint) interval; for smoke tests |
| `--dataloader_num_workers` | config value | lower it when `/dev/shm` is small |
| `--seed` | 42 | seeds the validation subsample, so every rank and every run evaluates the same clips |
| `--iters` | 800 | validation samples per dataset |
| `--interleave` | `true` | interleave the training sets |

### Output

```
~/{checkpoint_path}/whisper_ft_checkpoints/{machine}/{model}_{train}/{datasets joined by +}@{MonDD_HH-MM}/
    whisper_ft_config.json   settings of the run
    checkpoint-N/            Trainer checkpoints (model or adapter, processor, optimizer state)
    best/                    best-validation model + processor, plain Whisper weights
```

The path of `best/` is printed at the end of training. Logs go to W&B
(`{date}-WhisperFT-{train}-Exp:{exp}`) and TensorBoard in the run directory.

### Resume

```bash
torchrun --standalone --nproc_per_node=4 whisper_ft/train.py --exp 2 --train full \
    --datasets common_voice fleurs massive voxpopuli yodas \
    --restart false --machine <host> --datetime <MonDD_HH-MM>
```

Pass the same `--train`, `--datasets` and `--model_name` as the original run; they are part of the
run path.

### Evaluating an intermediate checkpoint

- `full` and `decoder`: any `checkpoint-N` can be used directly as the model path.
- `lora`: merge it first. This writes `<run>/checkpoint-N-merged`:

```bash
python whisper_ft/train.py --datasets x --export_checkpoint <run>/checkpoint-N
```

(`--datasets` is required by the parser but ignored here.)

## 3. Evaluate

The fine-tuned model is scored on the frozen manifests that `run_fair_eval.sh` already built
(`manifests/hungarian_{dataset}_test.jsonl`). **Do not rebuild them**: `compare` refuses runs that
used different manifests.

### 3a. Make sure the runs to compare against exist

The controlled comparison uses the `plain` decoding preset for every system. If you only have the
`legacy` / `whisper_standard` runs, create the `plain` ones first (per dataset):

```bash
ds=fleurs
torchrun --standalone --nproc_per_node=4 evaluations/fair_inference.py \
    --manifest manifests/hungarian_${ds}_test.jsonl \
    --out runs/hungarian_${ds}_test/whisper_plain --decoding plain

torchrun --standalone --nproc_per_node=4 evaluations/fair_speechLM.py \
    --manifest manifests/hungarian_${ds}_test.jsonl \
    --out runs/hungarian_${ds}_test/dual_fusion_plain --decoding plain --position_ids train \
    --exp 2 --machine <machine> --datetime <datetime> --name full --turn <step>
```

### 3b. Decode and compare the fine-tuned model

Edit the variables at the top of `evaluations/run_whisper_ft_eval.sh`:

| Variable | Meaning |
| --- | --- |
| `FT_MODEL` | `<run>/best`, a `checkpoint-N` (full/decoder) or a `checkpoint-N-merged` (lora) |
| `FT_TAG` | names the output folder `whisper_${FT_TAG}_${DECODING}`, e.g. `ft_full` |
| `DECODING` | `plain` (controlled), or `whisper_standard`, `penalized`, `legacy` |
| `MODEL_RUN` | Dual-Fusion run folder to compare against, e.g. `dual_fusion_plain` |
| `ZERO_SHOT_RUN` | zero-shot Whisper run folder, e.g. `whisper_plain` |

Then:

```bash
bash evaluations/run_whisper_ft_eval.sh                 # all five public test sets
bash evaluations/run_whisper_ft_eval.sh fleurs yodas    # only these
```

For each dataset this writes `runs/hungarian_{ds}_test/whisper_{FT_TAG}_{DECODING}/` with
`predictions.jsonl`, `metrics.json` and `run_config.json`, and a
`compare_{other}_vs_whisper_{FT_TAG}_{DECODING}.txt` for each comparison. Finished runs are skipped;
delete the folder (or call `fair_inference.py --overwrite`) to redo one.

The equivalent single commands:

```bash
torchrun --standalone --nproc_per_node=4 evaluations/fair_inference.py \
    --manifest manifests/hungarian_fleurs_test.jsonl \
    --out runs/hungarian_fleurs_test/whisper_ft_full_plain \
    --model_name <run>/best --decoding plain --verbalize_numbers on

python evaluations/fair_eval.py compare \
    runs/hungarian_fleurs_test/dual_fusion_plain \
    runs/hungarian_fleurs_test/whisper_ft_full_plain --verbalize on
```

### 3c. Results table

```bash
python evaluations/collect_results.py runs/hungarian_*_test \
    --model dual_fusion_plain --whisper whisper_ft_full_plain --bootstrap
```

`--whisper` is required once a test folder holds more than one `whisper*` run.

## 4. Things that affect fairness

- **Number verbalization.** The training targets have numbers spelled out, so the fine-tuned model is
  scored with `--verbalize_numbers on`, like Dual-Fusion. Zero-shot Whisper outputs digits and is
  scored with `off` by default; `compare --verbalize on` scores both runs against the same references.
- **Decoding.** Report `plain` vs. `plain` as the controlled result. `whisper_standard` (temperature
  fallback) is an "each system at its best" row, and `compare` prints a note when the presets differ.
- **Checkpoint selection.** Use `best/` (chosen on validation). Never pick a checkpoint from test scores.
- **SpecAugment.** Whisper's built-in masking is used: one 13-bin frequency mask and one 50-frame time
  mask per utterance. That matches the average size of Dual-Fusion's masks (up to 27 bins, up to
  100 frames), not the exact transform.
- **Audio longer than 30 s** is truncated in training and in evaluation for both systems; the
  `le_30s` subset in the metrics excludes those utterances.
- **Train/test text overlap** is recorded in each manifest's `.meta.json`
  (`n_reference_text_also_in_train`).

## 5. Tests

```bash
pytest tests/test_whisper_ft.py
```

These use a tiny randomly initialised Whisper, so they need no GPU, downloads or remote data.
