# Loading and preprocessing the local (proprietary) datasets

This guide covers the four proprietary Hungarian corpora that exist only on the remote GPU box: `dataocean_asr_657`, `dataocean_asr_659`, `datatang_asr_1` and `datatang_asr_2`. It also covers `dataocean_tts`, which has a constructor but is not in any dataset list. It explains how raw vendor files become NeMo-style manifests, how those manifests are split, filtered and normalized, and how they end up in the `DatasetDict` used for training.

Everything below was read from the code. The steps that the code does not do for you (renames, cache files, blacklist copies) are marked **manual**. Check them against what is actually on the remote before relying on them.

---

## 1. Where things live

| What | Path (on the remote, `~` = `/home/jovyan`) |
|---|---|
| Raw vendor data (read-only input) | `~/asr-data-segr/5th_lang/{DataOcean,DataTang}/...` (hard-coded in each constructor) |
| Processed dataset root | `data_args.dataset_path` = `/home/jovyan/asr-shared/csiargka/cache/datasets` |
| Per-dataset output | `{dataset_path}/hungarian/{dataset}/` |
| 16 kHz clips | `{dataset}/data/hungarian_train_clips/000000.wav, 000001.wav, ...` |
| Manifests | `{dataset}/manifests/*.json` (JSON Lines, one utterance per line) |
| Source-file list used for resume | `{dataset}/all_wav_files.txt` |
| Blacklists | `{dataset_path}/hungarian/bad_folder/{dataset}/{split}/bad_by_{filter}.csv` |

`dataset_path` is absolute in the YAML, so `os.path.join(os.path.expanduser('~'), dataset_path, ...)` resolves to it unchanged.

## 2. Pipeline at a glance

```
raw vendor files
   │  constructors/<dataset>.py            (resample to 16 kHz, segment, write clips + manifest)
   ▼
manifests/hungarian_train.json            (everything goes into "train" at this stage)
   │  manual: rename/copy → hungarian.json
   │  datatang_asr_1 only: assign_session()
   ▼
manifests/hungarian.json                  (the "full" manifest split.py looks for)
   │  preprocessing/split.py  (main_args.splitting: true, split_type: default|random)
   ▼
manifests/hungarian_{train,validation,test}_{default|random}.json
   │  preprocessing/irregularities.py     (blacklists; see §5 for the naming mismatch)
   ▼
bad_folder/{dataset}/{split}/bad_by_{duration,length,ratio,text}.csv
   │  preprocessing/prepare.py::make_data_module  (drop blacklisted, normalize, HF Dataset, interleave)
   ▼
DatasetDict{train, eval}  → speechLM_utils/train.py
```

## 3. Step 1: build clips and manifests (`constructors/`)

All constructors:
- read `config/my_config.yaml` (`Parser().get_args()` with no `exp`), so `language`, `dataset_path` and `sampling_rate` come from there;
- load audio with `librosa.load(path, sr=16000)` (this resamples and downmixes to mono) and write it with `soundfile`;
- number output clips sequentially (`{n:06d}.wav`) and append one JSON line per clip to `manifests/hungarian_{split}.json`. Every `__main__` uses `split='train'`;
- store `audio_source` (the original vendor file) in each row. The resume logic depends on it.

Run them from the repo root, e.g. `python constructors/dataocean_asr_657.py`.

### 3.1 Source formats

| Dataset | Constructor / class | Raw layout | Segmentation | Manifest extras |
|---|---|---|---|---|
| `dataocean_asr_657` | `dataocean_asr_657.py` / `dataocean_asr_657` | `DataOcean/King-ASR-657/DATA/CHANNEL{c}/WAVE/SPEAKER{id}/SESSION0/*.wav` + `CHANNEL{c}/SCRIPT/{c}{id}0.TXT` (`file_id<TAB>transcript`) | none, one wav = one utterance | `subject` (speaker id), `channel` |
| `dataocean_asr_659` | `dataocean_asr_659.py` / `dataocean_asr_659` | `DataOcean/King-ASR-659/DATA/WAVE/C{n}/HU-HU_U{spk}_S{sess}.wav` + `DATA/SCRIPT/HU-HU_U{spk}_S{sess}.TextGrid` | cut by the intervals of the first TextGrid tier; drops `<sil>`, `sp`, `sil`, `[no-speech]`, empty | `subject` (`U` id), `channel` (= session digit) |
| `datatang_asr_1` | `datatang_asr_1.py` / `datatang_asr_part1` | `DataTang/data/category/*.txt` + matching `*.wav`, names **not** starting with `G`. Long-form; each txt line is `start<TAB>end<TAB>speaker<TAB>text` (seconds) | cut by the timestamps; drops silence tags, `[N]`, empty | `subject` (speaker label from txt), later replaced by `session` |
| `datatang_asr_2` | `datatang_asr_2.py` / `datatang_asr_part2` | `DataTang/data/category/G*/G*.txt` + `G*.wav` next to it, one utterance per file | none | `subject` = part before `S` in the file id (e.g. `G00001`) |
| `dataocean_tts` | `dataocean_tts.py` / `dataocean_tts` | **inside** the target dir: `{dataset_path}/hungarian/dataocean_tts/batch*/corpus_text.txt` + `batch*/wavs/*.wav` | none | none (no speaker info) |

Every row ends up with `audio_filepath`, `audio_source`, `duration`, `text` and the extras above. `prepare.py` adds `index` (the line number) and `dataset_name` at load time. They are not stored on disk.

### 3.2 Resumable processing (`all_wav_files.txt` + `preprocessing/full.py`)

The four ASR constructors are written to survive interruptions on network storage. Each run works like this:
1. `preprocessing/full.py::check_full_<dataset>(manifest, all_wav_files.txt)` compares the set of `audio_source` values already in the manifest with the list of raw wavs.
2. It returns the *incomplete* groups: (channel, speaker) pairs for DataOcean, base wav paths for DataTang.
3. The constructor deletes from the manifest every row that belongs to an incomplete group, continues numbering from the largest kept clip id plus 1, and only reprocesses those groups.

`remove=True` deletes the clip folder and manifest first. For 659 and both DataTang constructors it also skips the check and reprocesses everything.

**Manual prerequisites:**
- `all_wav_files.txt` must exist in `{dataset_path}/hungarian/{dataset}/` before the first run. The constructors never create it. `full.py::generate_wav_cache_shell` can create it, but only the DataTang branches work. The generic branch builds a broken path (it prefixes an absolute path and has no space before `-type`), and `__main__` passes `is_datatang_part1=True` for `datatang_asr_2`. Running `find` by hand is safer:
  ```bash
  R=/home/jovyan/asr-data-segr/5th_lang
  D=/home/jovyan/asr-shared/csiargka/cache/datasets/hungarian
  find $R/DataOcean/King-ASR-657/DATA -type f -iname "*.wav"            > $D/dataocean_asr_657/all_wav_files.txt
  find $R/DataOcean/King-ASR-659/DATA -type f -iname "*.wav"            > $D/dataocean_asr_659/all_wav_files.txt
  find $R/DataTang/data/category -type f -iname "*.wav" ! -iname "G*"   > $D/datatang_asr_1/all_wav_files.txt
  find $R/DataTang/data/category -type f -iname "G*.wav"                > $D/datatang_asr_2/all_wav_files.txt
  ```
- **DataOcean 657/659:** `check_full_dataocean_*` reads the manifest without a `FileNotFoundError` guard. On a first run, create an empty manifest with `touch .../manifests/hungarian_train.json`. 657 always runs the check, even with `remove=True`, so the `touch` is needed after a removal too.
- **DataOcean 657/659 when nothing is missing:** the check function returns `None` instead of an empty set, so the constructor fails with `TypeError: object of type 'NoneType' has no len()` instead of printing "100% complete". Read that error as "already done".
- **DataTang:** missing manifest or cache files are handled.

Completeness can also be audited without reprocessing. Edit `dataset_name` (and `create_txt`) at the bottom of `preprocessing/full.py` and run `python preprocessing/full.py`.

### 3.3 Per-dataset notes

- **dataocean_asr_659:** the loop stops at `WAVE/C1` (`if batch_clip_folder == 'C1': break`). The apparent intent is to keep a single channel. `os.listdir` order is not guaranteed, though, so check which channel folders actually got processed. `all_wav_files.txt` lists every channel, so the audit will keep reporting the other channels as incomplete.
- **dataocean_asr_659:** irregularities uses stricter thresholds for this dataset (`DATAOCEAN_659_THRESHOLDS`), but see §5: they are currently not applied.
- **datatang_asr_1:** the speaker labels in the long-form txt are not usable for a speaker-disjoint split, so after the manifest is complete, `__main__` runs `assign_session()` instead of the loader. That step reads `manifests/hungarian.json`, drops `subject`, and sets `session` = the part of the source wav filename before the first `_`. Order of operations:
  1. Edit `__main__` to call `load_datatang_subset('train')` and run it until the audit passes.
  2. **Manual:** rename `hungarian_train.json` → `hungarian.json`.
  3. Edit `__main__` back to `assign_session()` and run it.
- **dataocean_tts:** always wipes and rebuilds. `total_processed` resets to 0 for every `batch*` folder, so clips from later batches overwrite earlier ones and the manifest ends up with duplicate `audio_filepath`s. It has no `subject`/`session`, so only `split_type: random` works for it. Fix the counter before using it.

### 3.4 Manual: produce the full manifest

`split.py` expects the unsplit manifest at `manifests/hungarian.json`, but the constructors write `manifests/hungarian_train.json`. Rename or copy it for each local dataset (datatang_asr_1 already did this in §3.3).

To check the result (hours, sample counts, speakers/sessions, sample rate, example transcripts), run `python preprocessing/scan.py`. Its paths are hard-coded to the remote.

## 4. Step 2: train / validation / test split (`preprocessing/split.py`)

`splitter(exp=...).split(datasets=[...])` returns `{'train': {name: path}, 'validation': {...}, 'test': {...}}`. Public datasets use `hungarian_{split}.json`. Any dataset whose name contains `dataocean` or `datatang` goes through this branch instead:

| `main_args.splitting` | What happens |
|---|---|
| `true` | Reads `manifests/hungarian.json` and **regenerates** `hungarian_{train,validation,test}_{split_type}.json` every time `split()` is called. That means every training launch and every `build-manifest`, and with `torchrun` every rank writes the same files. |
| `false`, and the manifests folder has **> 3 files** | Uses the existing `hungarian_{split}_{split_type}.json` files. |
| `false`, **> 3 files**, no `_{split_type}` file, but all three of `hungarian_{train,validation,test}.json` exist | Uses those three files. A lone `hungarian_train.json` (the constructor's unsplit output) is never used as the train split. |
| `false`, and the folder has **≤ 3 files** | Uses `hungarian.json` as **train only**. Validation and test get nothing from this dataset. |

The "> 3 files" test counts *every* file in `manifests/` (`hungarian.json`, a leftover `hungarian_train.json`, a `.tmp`, ...). It does not check that the split files exist.

Split types (`main_args.split_type`):
- **`default`: speaker/session-disjoint by duration.** Groups by `subject` if that column exists and is not all null, otherwise by `session` (otherwise `ValueError`). Groups are taken **in sorted id order, without shuffling**, and assigned by cumulative duration: the first 60 % go to train, the next 20 % to validation, the last 20 % to test (`test_split=0.2`). The speaker lists are printed. The result is deterministic, but speakers are not text-disjoint. `fair_eval.py build-manifest` reports how many test references also appear in train.
- **`random`: utterance-level shuffle** with seed 42, 90 % / 9 % / 1 %.

Recommended workflow: set `splitting: true` once, run the split, check the printed speaker lists and sample counts, then set `splitting: false` so the split files stay frozen:
```bash
python -c "import sys; sys.path.insert(0,'.'); from preprocessing.split import splitter; \
splitter(exp=0).split(datasets=['dataocean_asr_657','dataocean_asr_659','datatang_asr_1','datatang_asr_2'])"
```
(`split.py`'s own `__main__` is broken: it passes an unknown `splitting=` kwarg.)

`splitter.__init__` ignores its `conf` argument and always reloads the YAML for its own `exp` (default 0). `fair_eval.py` and `speechLM.py` call `splitter(conf=conf)`, so they always split with `my_config.yaml`. That only matters if the data settings differ between config files.

## 5. Step 3: data-quality blacklists (`preprocessing/irregularities.py`)

```bash
python preprocessing/irregularities.py --datasets dataocean_asr_657 dataocean_asr_659 datatang_asr_1 datatang_asr_2 \
                                       --splits train validation test
```
For each (dataset, split), this reads `manifests/hungarian_{split}.json` and writes four CSVs to `bad_folder/{dataset}/{split}/`, each with a `filepath` column:

| Filter | Rule (values actually used = `DEFAULT_THRESHOLDS`) |
|---|---|
| `duration` | duration < 1 s or > 30 s |
| `length` | normalized text without punctuation shorter than 2 characters |
| `ratio` | normalized characters per second < 2 or > 30 |
| `text` | empty text, > 40 % inside `<lang:..>` tags, empty after normalization, a character outside the Hungarian alphabet / digits / basic punctuation, or no letters |

Known issues:
- `run_check` computes per-dataset thresholds (`DATASET_CONFIGS`, i.e. the stricter `dataocean_asr_659` values) but then always passes `DEFAULT_THRESHOLDS`.
- **Naming mismatch for local data.** The script looks for `hungarian_{split}.json`, but after splitting the local datasets have `hungarian_{split}_{split_type}.json` (and the constructors' `hungarian_train.json`). For local datasets it therefore only produces `bad_folder/{dataset}/train/` (from the unsplit constructor output) and prints "No such split" for validation and test.

How blacklists are consumed (`prepare.py::get_data`): for every requested filter it opens `bad_folder/{dataset}/{split}/bad_by_{filter}.csv`. If **any** of them is missing, it prints "No Blacklist (!!!)" and calls `exit()`. `train.py` catches `Exception`, not `SystemExit`, so this ends the run. Rows are dropped by exact `audio_filepath` match. That match is independent of how the manifest was split, so a blacklist computed on the full manifest is valid for every split. **Manual workaround** until the script handles split names: run it on the full manifest (`hungarian_train.json` / `hungarian.json`), then copy `bad_folder/{dataset}/train/*.csv` into `validation/` and `test/` for each local dataset. Confirm what is already on the remote first.

`train.py --filters` defaults to `duration length text`. `ratio` is computed but only applied if you pass it.

## 6. Step 4: load into Hugging Face (`preprocessing/prepare.py`)

`speechLM_utils/train.py` calls:
```python
make_data_module(DATASETS, bad_folder, filters=FILTERS,
                 micro_data=..., train_samples=micro_size, eval_samples=--iters,
                 do_interleave=--interleave, temperature=interleave_temperature,
                 randomize=randomize, normalize_type=normalize, exp=--exp)
```
1. **Split resolution:** `splitter(exp).split(datasets)` (see §4). Test is resolved but not loaded here.
2. **Per dataset (`get_data`):** read the manifest line by line, set `index` = line number and `dataset_name`, then drop blacklisted `audio_filepath`s. Train is subsampled to `micro_size` only when `micro_data: true`. Validation is always subsampled to `--iters` (default 800) per dataset with an **unseeded** `random.sample`, so the eval subset changes between launches and can differ between DDP ranks.
3. **To HF (`get_typed_data`):** columns `audio` (path), `reference` (text), `duration`, `index`, `dataset_name`. **Every row needs `duration`.** The text is normalized with `dual_fuse_args.normalize`:
   - `default` → `preprocessing/normalize.py::normalize(with_signs=True)`: NFC; unify quotes and dashes; strip a leading `speaker:` tag, `~` cut-off marks, `[...]`, `((...))`, `(...)` and `<...>` notes and stray brackets/apostrophes; verbalize digits with `num2words(lang='hu')`; drop `#tags`; put spaces around punctuation; keep the original case.
   - `whisper` → `BasicTextNormalizer` (lowercase, punctuation removed).
   
   Then `audio` is cast to `Audio(sampling_rate=16000)`, so decoding happens lazily in the collator.
4. **Mixing:** with several datasets and `--interleave true`, train uses `interleave_datasets` with probabilities ∝ `size ** (1/interleave_temperature)` (1.2 by default, a mild flattening toward the small sets) and `stopping_strategy="all_exhausted"`. Small sets are therefore repeated until the largest is used up. Otherwise the sets are concatenated. `randomize: true` shuffles train (seed 42). Validation is always concatenated.
5. Returns `DatasetDict({'train', 'eval'})`.

Training on the local sets only:
```bash
torchrun --standalone --nproc_per_node=4 speechLM_utils/train.py --exp 0 \
    --datasets dataocean_asr_657 dataocean_asr_659 datatang_asr_1 datatang_asr_2 \
    --filters duration length text
```

## 7. Checklist for adding or rebuilding a local dataset

1. Raw data under `~/asr-data-segr/5th_lang/...`. Adjust `load_dir` in the constructor if it moved.
2. `find ... > {dataset}/all_wav_files.txt` (§3.2). For DataOcean, `touch` the manifest on a first run.
3. Run the constructor and repeat until the `full.py` audit passes.
4. Rename `hungarian_train.json` → `hungarian.json`. For datatang_asr_1, run `assign_session()`.
5. `python preprocessing/scan.py` to check hours, speakers and transcripts.
6. `splitting: true`, run `splitter(...).split(...)`, check the speaker lists, then `splitting: false`.
7. Run `irregularities.py`, then make sure `bad_folder/{dataset}/{train,validation}/bad_by_{filter}.csv` exist for every filter you will train with (§5).
8. For a new dataset name, make sure it contains `dataocean` or `datatang` (that is what routes it through the split logic) and add it to `main_args.datasets` in every `my_config*.yaml` you use.
