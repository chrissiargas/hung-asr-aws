# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Hungarian ASR research code (forked from an earlier Greek ASR project, so many docs/comments still say "Greek"). The main model is a **Dual Fusion** speech-LLM: a Whisper encoder (`openai/whisper-large-v3`) fused into a decoder LLM (`elte-nlp/Racka-4B` by default) via (1) a prompt adapter that inserts downsampled audio as pseudo-tokens and (2) gated cross-attention injected into selected LLM layers. It is trained with HF `Seq2SeqTrainer` + LoRA and compared against plain Whisper.

Code is developed locally in PyCharm and run on a remote GPU box (Kubeflow notebook, `/home/jovyan`, 4 GPUs). Data, caches and checkpoints live only on that remote, so most scripts can't run locally. The env is conda `nemo2` (Python 3.10, `environment.yml`). The root `README.md` maps the paper's sections to the code.

Credentials come only from the environment: `HF_TOKEN`, `WANDB_API_KEY`, `MDC_API_KEY` (Common Voice download), `ASSEMBLYAI_API_KEY` (AssemblyAI baseline). Never hard-code keys.

## Running things

Run everything from the repo root. Each entrypoint does `sys.path.insert` on the repo root and imports packages as `config.*`, `preprocessing.*`, `speechLM_utils.*`.

```bash
# Train (config/my_config.yaml when --exp 0, else config/my_config_exp{N}.yaml)
torchrun --standalone --nproc_per_node=4 speechLM_utils/train.py --exp 1 --datasets common_voice fleurs ...
#   --restart false --machine <host> --datetime <MonDD_HH-MM>   -> resume an existing run
#   --filters duration length text                              -> which bad_folder blacklists to apply

# Fair Whisper-vs-DualFusion evaluation (edit EXP/DATETIME/MACHINE/TURN at the top of the script first)
bash evaluations/run_fair_eval.sh [dataset ...]
python evaluations/fair_eval.py build-manifest --exp 2 --datasets fleurs --split test --out manifests/hungarian_fleurs_test.jsonl
python evaluations/fair_eval.py compare <model_run_dir> <whisper_run_dir>
python evaluations/fair_eval.py score <run_dir>
python evaluations/collect_results.py runs/hungarian_*_test     # aggregate table / CSV / LaTeX

# Data-quality blacklists
python preprocessing/irregularities.py --datasets fleurs yodas --splits train validation test

# Build a dataset's audio + manifests (one script per source; local sets: see readme_loading.md)
python constructors/fleurs.py
python constructors/dataocean_asr_657.py      # needs all_wav_files.txt; resumable
python preprocessing/full.py                  # completeness audit (edit dataset_name at the bottom)
python preprocessing/scan.py                  # hours / speakers / sample rate of the local sets
```

`run_inference.sh` and `run_speechLM.sh` are the Whisper-only and model-only halves of `run_fair_eval.sh`.

```bash
# Fine-tuned Whisper baseline: same data path and step budget as the Dual-Fusion run of --exp
torchrun --standalone --nproc_per_node=4 whisper_ft/train.py --exp 2 --train full --datasets common_voice fleurs ...
#   --train full | decoder (encoder frozen) | lora (merged on export);  --restart false --machine --datetime -> resume
bash evaluations/run_whisper_ft_eval.sh [dataset ...]   # edit FT_MODEL etc. at the top; reuses the frozen manifests
```

```bash
# Tests: CPU-only, no model downloads (pytest.ini sets testpaths=tests, pythonpath=.)
pytest
pytest tests/test_fair_eval.py::<test_name>        # single test
ruff check --select E9,F63,F7,F82 .                 # the lint gate CI runs
```
GitHub Actions (`.github/workflows/tests.yml`) runs the ruff check and `pytest` on every push. It installs CPU torch plus `tests/requirements.txt`, so new tests must not need a GPU, model weights or the remote data.

Transcript-quality filtering of the DataOcean/DataTang sets with an external LLM judge (Whisper + Gemma 4 on vLLM, run on another GPU machine) is documented in `asr-judge-instructions.md`. The bundle with the code lives at `/data-sinno/c.siargkas/projects/asr-judge/`. Its result plugs in as an extra blacklist: `--filters ... judge` → `bad_folder/{dataset}/{split}/bad_by_judge.csv`.

## Architecture

### Config flow
- `config/parser.py::Parser.get_args(exp)` loads the YAML. It has four top-level sections: `data_args`, `main_args`, `dual_fuse_args`, `eval_args`. **Every key that the parser reads must exist in the YAML**, and unknown top-level sections fail an assert. When you add a model option, add it to `parser.py` and to *every* `my_config*.yaml`.
- `speechLM_utils/environment.py::set_environment()` must run **before any Hugging Face import**. It sets `HF_HOME`, `HF_DATASETS_CACHE` and `TMPDIR` from the config. Entrypoints call it at the top of the file.
- Paths in the config are joined under `~` (`os.path.join(os.path.expanduser('~'), ...)`), so absolute paths in YAML override that.
- `config/paths.py::remap` rewrites path prefixes from the `ASR_PATH_MAP` env var (`old=new;...`). The parser applies it to the config paths, `prepare.get_data` to manifest `audio_filepath`s (after the blacklist match, which stays on the original string), and `fair_eval.iter_audio_batches` to frozen test manifests. Manifests and blacklists from the old Kubeflow box keep their `/home/jovyan/...` paths on disk.

### Data layout and loading
**`readme_loading.md` is the detailed guide to the local/proprietary data pipeline** (dataocean/datatang constructors, resume logic, splitting, blacklists, manual steps, known bugs). Read it before touching any of these files.

- `constructors/<dataset>.py` downloads or converts each source into 16 kHz clips at `{dataset_path}/{language}/{dataset}/data/{language}_{split}_clips/NNNNNN.wav`, plus NeMo-style JSONL manifests in `.../manifests/`. On disk, each row has `audio_filepath`, `text`, `duration`. The local sets also store `audio_source` (the raw vendor file) and `subject`/`session`/`channel`. `index` (line number) and `dataset_name` are added at load time, not stored.
- The local sets (`dataocean_asr_657`, `dataocean_asr_659`, `datatang_asr_1`, `datatang_asr_2`; `dataocean_tts` is unused) read raw vendor data from the hard-coded `~/asr-data-segr/5th_lang/{DataOcean,DataTang}/...`. Their constructors are resumable. `preprocessing/full.py::check_full_*` compares the manifest's `audio_source` values with `{dataset}/all_wav_files.txt` (a `find` listing you create by hand) and only reprocesses incomplete speakers/files. The constructors write `{language}_train.json`, but `split.py` expects the unsplit manifest at `{language}.json`, so that file has to be renamed by hand.
- `preprocessing/split.py::splitter` resolves the manifest files for each split. Public sets use `{language}_{split}.json`. Any dataset whose name contains `dataocean` or `datatang` takes a different path:
  - `main_args.splitting: true` regenerates `{language}_{split}_{split_type}.json` from `{language}.json` on **every** call. `split_type: default` is a speaker/session-disjoint 60/20/20 split by cumulative duration over sorted group ids. `split_type: random` is a 90/9/1 split with seed 42.
  - `splitting: false` reuses those files if `manifests/` holds more than 3 files. If none of them exist but all three of `{language}_{train,validation,test}.json` do, it uses those (this is how the local sets are stored on space). With 3 files or fewer it uses `{language}.json` as train only.
  - `splitter.__init__` ignores its `conf` argument and reloads the YAML for its own `exp` (default 0).
- `preprocessing/irregularities.py` writes blacklists to `{dataset_path}/{language}/bad_folder/{dataset}/{split}/bad_by_{filter}.csv` (filters: `duration`, `length`, `ratio`, `text`). It reads `{language}_{split}.json` only, so it does not see the local sets' `_{split_type}` split files. Its per-dataset thresholds (`DATASET_CONFIGS`) are computed but never applied.
- `preprocessing/prepare.py::make_data_module` drops blacklisted filepaths (exact `audio_filepath` match). If a requested filter's CSV is missing for any (dataset, split), it **calls `exit()`**. It then normalizes the text (`preprocessing/normalize.py`, or Whisper's `BasicTextNormalizer` when `normalize: whisper`) and builds a `DatasetDict{train, eval}`. Validation is subsampled to `--iters` per dataset with an unseeded `random.sample`. With several datasets, train is interleaved with probabilities ∝ `size**(1/interleave_temperature)` and `all_exhausted`.

### Model and training (`speechLM_utils/`)
- `dual_fusion_model.py::DualFusionModel` is the whole model: the adapter, downsamplers (`downsamplers.py`, including CIF), cross-attention `InjectionLayer` wrappers (`continuous_fusion_utils.py`), optional layer-wise fusion weights, and auxiliary heads (CTC, duration, audio forecasting). `get_named_params()` returns parameter groups (`lora`, `adapter`, `cross_attn`, `downsamplers`, ...). `train.py` uses them to build an AdamW with separate `lora_lr`/`proj_lr`.
- `model.py::get_model` maps the config onto the constructor. `load_weights` loads only the trained submodules, filtered by key substring, and rewrites layer keys for the PEFT-wrapped LM. If you rename a trainable submodule, update `trained_keys` there and the loader in `evaluations/fair_speechLM.py`.
- `data_collator.py::DataCollator` builds the Whisper features, the prompt and label tokens, and the auxiliary targets. `trainers.py::MultiLossTrainer` adds the auxiliary losses to the LM loss.
- `two_stage: true` runs stage 1 (adapters and cross-attn only) into `<run>/stage1`, then stage 2 (LoRA on, adapters frozen) into `<run>/stage2`.

### Fine-tuned Whisper baseline (`whisper_ft/`)
`whisper_ft/train.py` fine-tunes `WhisperForConditionalGeneration` on the output of the same `make_data_module` call as `speechLM_utils/train.py`. Batch size, steps, eval/save cadence and early stopping default to `dual_fuse_args.training_args` of `--exp`; the CLI only overrides them. The gradient accumulation is rescaled so the effective batch matches a Dual-Fusion run on `--reference_gpus` (default 4) GPUs. `whisper_ft/check_data.py` is the pre-flight check; `whisper_ft/SPACE.md` covers the 2 × B300 notebooks. Runs go to `~/{checkpoint_path}/whisper_ft_checkpoints/{machine}/{model}_{train}/{datasets joined by +}@{date}/`, with the best-validation model plus processor exported to `best/`. That folder (or any `checkpoint-N` of a full/decoder run) is passed to `fair_inference.py --model_name`. LoRA checkpoints must be merged first (`--export_checkpoint`). The fine-tuned model learns verbalized numbers, so it is scored with `--verbalize_numbers on`. With two `whisper*` folders per test set, `collect_results.py` needs `--whisper <folder>`.

### Checkpoints and run identity
`checkpoint.py::get_checkpoint` writes runs to:
`~/{checkpoint_path}/dual_fusion_checkpoints/{machine or hostname}/{whisper-name}_{llm-name}/{datasets-list}@{MonDD_HH-MM}/checkpoint-{step}`.
A fresh run dumps the effective `dual_fuse_args` to `config.json` in the run dir. On resume or eval, **that `config.json` overrides the YAML**, so changing the YAML does not affect an existing run's architecture. Evaluation identifies a model by `--exp --machine --datetime --turn` (turn = checkpoint step). `--exp` must match the training config. `fair_eval.py build-manifest` loads that config, but because `splitter` reloads its own config, the test split itself always comes from `my_config.yaml`. Only `my_config.yaml` and `my_config_exp1.yaml` are tracked, while `run_fair_eval.sh` uses `EXP=2`, so `my_config_exp2.yaml` must exist on the remote.

### Evaluation (`evaluations/`)
- The `fair_*` scripts are the current, reproducible pipeline. `fair_eval.py build-manifest` freezes a test set, records audio hashes and checks for train overlap. `fair_inference.py` (Whisper) and `fair_speechLM.py` (Dual Fusion) shard across GPUs with torchrun and write `predictions.jsonl`. Finished runs are skipped, and `--overwrite` forces a rerun. `compare` runs a paired bootstrap. Decoding presets live in `fair_eval.py::DECODING_PRESETS`, and WER normalization (including Hungarian number verbalization via `num2words`) lives in `normalize_nwer`/`normalize_wer_punct`.
- `inference.py`, `speechLM.py`, `api_inference.py` (AssemblyAI), `LLM.py`, `utils.py` and `vizualizations.py` are the older evaluation, analysis and plotting scripts.

Logging goes to W&B (entity `chrissiargas-innoetics`, project `Hungarian-ASR`; run name `{date}-Exp:{exp}`) and to TensorBoard in the run dir.

## Gotchas
- `preprocessing/README.md` still describes the old flat `bad_by_{filter}_{dataset}_{split}.csv` blacklist naming and irregularity checks (SNR, VAD, LID, Cleanlab) that `irregularities.py` no longer runs. Trust the code and `readme_loading.md`.
- Dataset name mismatch: `constructors/massive.py` writes to `speech_massive/` and `train.py`'s default `--datasets` says `speech_massive`, but the YAML and `run_fair_eval.sh` say `massive`. The folder name on disk is what counts.
- Constructors always use `my_config.yaml` (`Parser().get_args()` with no exp). Each one's `__main__` is edited by hand to choose the split and the step (for example `datatang_asr_1` toggles between `load_datatang_subset` and `assign_session`).
- With `splitting: true` and `torchrun`, every rank rewrites the same split files. Generate the splits once, then set `splitting: false`.
- `.gitignore` excludes `wandb/`, `runs/`, `manifests/`, `tmp/`, `__pycache__/`, `.idea/`, `.env` and the scratch scripts `lab.py`, `migrate.sh`, `constructors/test.py`. Run outputs belong in W&B or on the remote, not in git.
