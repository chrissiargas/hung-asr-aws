# Running the ASR judge on the DataOcean / DataTang data

Instructions for a person or a coding agent working on a **new GPU machine**. The goal is to check every transcript in the four proprietary Hungarian datasets (`dataocean_asr_657`, `dataocean_asr_659`, `datatang_asr_1`, `datatang_asr_2`) against its audio, and to turn the result into a blacklist that the `hung-asr` training code already understands.

Read the whole file once before starting. Section 8 lists what to verify, because some facts here were taken from code, not from the machines.

## Where everything is: the bundle

Everything needed is on the shared NAS, which every server machine can reach:

```
/data-sinno/c.siargkas/projects/asr-judge/          ($BUNDLE)
├── asr-judge-instructions.md   this file
├── readme_loading.md           how the DataOcean/DataTang manifests were built (hung-asr data pipeline)
├── judge_bridge.py             hung-asr manifests -> judge input; judge output -> training blacklists (§5)
└── judge/                      copy of the colleague's asr-judge code (no venv, logs or pidfiles)
    ├── run_asr_judge.py, start_judge_server.sh, stop_judge_server.sh, README.md, requirements.lock.txt
    ├── tests/                  offline unit tests
    ├── dicts/                  Hunspell dictionaries (hu_HU, el_GR), required
    ├── testdata/               test audio + smoke_manifest.jsonl (4 Hungarian clips) + eval_manifest.jsonl (600 labelled clips)
    └── reference_runs/eval_out_v4/   the colleague's labelled FLEURS run (source of the numbers in §1.1)
```
The colleague's original is `/data-sinno/g.vamvouk/asr-judge/`. Don't run anything from there.

You also need the `hung-asr` repo (`hung-asr-aws`, git) on the machine where you run `judge_bridge.py export`.

---

## 0. TL;DR for an agent

1. Copy `$BUNDLE/judge` to the GPU machine's local disk. Make sure the `hung-asr` repo is present and the processed clips are readable (§2.4).
2. Build the judge's venv and start the vLLM servers, with a layout that fits the GPUs (§4). Run the smoke test.
3. Run `$BUNDLE/judge_bridge.py export` to produce one judge manifest per dataset (§5, §6.1).
4. Run `run_asr_judge.py` with `--limit 500` on each dataset. Report the outcome stats to the user and **wait for their go-ahead** (§6.2).
5. Do the full runs inside `tmux`, then `judge_bridge.py blacklist`. Copy the CSVs to the training machine's `bad_folder` (§6.3–6.5).
6. Training then uses `--filters duration length text judge` (§7).

---

## 1. What the asr-judge does

Code: `$BUNDLE/judge/`, a copy of a colleague's `/data-sinno/g.vamvouk/asr-judge/`. The main files are `run_asr_judge.py` (≈3.6k lines), `start_judge_server.sh`, `stop_judge_server.sh` and `README.md`.

It is a **transcript-quality filter**. For each `[audio clip + transcript]` pair it does the following:

1. **Ear.** Whisper large-v3, served by vLLM, transcribes the clip.
2. **Diff.** A deterministic word-level alignment between Whisper's output and your transcript. It computes WER, CER, a diacritics-insensitive WER and spacing-only differences. A Hunspell `hu_HU` dictionary marks Whisper words that are not real words (`asr_suspect`), and those do not count against your transcript (`wer_excl_asr_suspect`).
3. **Judge.** Gemma 4 12B-it, served by vLLM, gets the audio, your transcript and the diff. The prompt includes a Hungarian rubric: case suffixes, vowel harmony, vowel and consonant length, morphemic spelling, j/ly. The judge returns a structured JSON verdict:

   | Field | Values |
   |---|---|
   | `independent_phonetic_observation` | what it hears, written before it judges |
   | `acoustic_quality` | `clean`, `noisy`, `truncated_start_or_end`, `unintelligible`, `wrong_language` |
   | `error_category` | `none`, `verbatim_mismatch`, `itn_number_mismatch`, `hungarian_morphology_error`, `greek_homophone_orthography`, `severe_audio_corruption` |
   | `discrepancy_explanation` | free text |
   | `suggested_correction` | corrected transcript or null |
   | `alignment_score` | 1 (wrong) … 5 (exact) |
   | `judge_confidence` | 1 … 5 |

4. **Deterministic overrides**, recorded in `overrides`:
   - `gross_mismatch`: CER ≥ 0.65 **and** WER ≥ 0.80 against Whisper, with at least 3 Whisper words. The transcript is the wrong sentence and gets forced to alignment 1.
   - `no_effective_correction` / `correction_follows_asr_error` / `reverted_asr_nonwords`: undo false alarms where the judge's "correction" changes nothing real, or only copies a Whisper non-word.
5. **Escalation.** The clip is escalated if confidence ≤ 3, or alignment == 3, or the judge says OK while WER ≥ 0.30, or the judge says bad while WER ≤ 0.05. Escalated clips go to `b300_escalation_queue.jsonl`, which nothing consumes yet.
6. **Strict accept rule.** `accepted = true` only if all of these hold: alignment 5, category `none`, quality `clean`/`noisy`, confidence ≥ 4, not escalated, no `gross_mismatch`, and `wer_excl_asr_suspect` ≤ 0.05 for Hungarian.

**Outputs** go to `--output-dir`:

| File | Content |
|---|---|
| `judgments.jsonl` | one full record per judged clip: `id`, `text`, `asr_transcript`, `asr_diff{wer, cer, wer_excl_asr_suspect, ops...}`, `verdict{...}`, `overrides`, `escalated`, `accepted`, `reject_reasons`, `reference_source` |
| `accepted.jsonl` | the strict-accepted subset |
| `skipped_clips.jsonl` | `id`, `reason` (`missing_file`, `decode_failure`, `audio_too_long` (> 30 s), `audio_too_short` (< 0.1 s), `audio_silent`, `empty_transcript`, `malformed_manifest_line`, `unsupported_language`) |
| `failed_clips.jsonl` | requests that failed after retries; rerunning retries them |
| `b300_escalation_queue.jsonl` | escalated clips |

**Resuming:** rerun the same command with the same `--output-dir`. Clips already judged or skipped are not redone. `--retry-skipped` retries skipped clips. Ctrl-C stops cleanly.

**Input manifest format** (JSONL): `{"id": ..., "audio_path": ..., "text": ..., "language": "hu"}`. `audio_path` is absolute, or relative to `--audio-root` (default: the manifest's directory). Extra keys are ignored. Audio can be any format at any sample rate; it is converted to 16 kHz mono in memory.

### 1.1 How good it is (measured on the colleague's labelled FLEURS run `judge/reference_runs/eval_out_v4`, Hungarian)

| Clip type (n) | Dropped by **strict** (not accepted) | Dropped by **lenient** (§5) |
|---|---|---|
| correct transcript (60) | 40 % | 0 % |
| one injected word error (180) | 97 % | 0 % |
| entirely wrong sentence (60) | 100 % | 100 % |

- **Strict** is precise but expensive: it throws away about 40 % of *correct* clean read speech, and probably more on conversational DataTang/DataOcean audio.
- **Lenient** only removes clear failures: wrong sentence, alignment ≤ 2, unintelligible, wrong language, corrupted audio. It does not catch single-word errors.

The recommended default for a training blacklist is **lenient**, because it keeps the hours. Choose after the trial run (§6.2).

---

## 2. The data

### 2.1 Raw vendor data (input to the hung-asr constructors; *not* fed to the judge)

Location on the Kubeflow box: `/home/jovyan/asr-data-segr/5th_lang/`

| Dataset | Raw layout | Unit |
|---|---|---|
| `dataocean_asr_657` (King-ASR-657) | `DataOcean/King-ASR-657/DATA/CHANNEL{c}/WAVE/SPEAKER{id}/SESSION0/*.wav` + `CHANNEL{c}/SCRIPT/{c}{id}0.TXT` (`file_id<TAB>transcript`) | one wav = one utterance |
| `dataocean_asr_659` (King-ASR-659) | `DataOcean/King-ASR-659/DATA/WAVE/C{n}/HU-HU_U{spk}_S{sess}.wav` + `DATA/SCRIPT/HU-HU_U{spk}_S{sess}.TextGrid` | long recordings, cut by the TextGrid intervals |
| `datatang_asr_1` | `DataTang/data/category/*.txt` + `*.wav` (names not starting with `G`). Each txt line is `start<TAB>end<TAB>speaker<TAB>text` | long recordings, cut by the timestamps |
| `datatang_asr_2` | `DataTang/data/category/G*/G*.txt` + `G*.wav` | one wav = one utterance |

### 2.2 Processed clips + manifests (**this is what the judge must see**)

The hung-asr constructors (`constructors/<dataset>.py`) have already segmented and resampled everything. Judge these clips, not the raw files, for three reasons:
- they are exactly the units the model trains on;
- the long-form raw files (659, datatang_1) exceed the judge's 30 s limit;
- the blacklist is keyed on their paths.

Location on the Kubeflow box (`data_args.dataset_path` + `language`):
```
/home/jovyan/asr-shared/csiargka/cache/datasets/hungarian/
├── dataocean_asr_657/
│   ├── data/hungarian_train_clips/000000.wav, 000001.wav, ...   (16 kHz mono WAV)
│   ├── manifests/hungarian.json                (full, unsplit manifest; may still be named hungarian_train.json)
│   ├── manifests/hungarian_{train,validation,test}_default.json  (speaker-disjoint splits, if generated)
│   └── all_wav_files.txt                       (raw-file listing used by the constructor's resume logic)
├── dataocean_asr_659/ ...   (same structure)
├── datatang_asr_1/ ...
├── datatang_asr_2/ ...
└── bad_folder/{dataset}/{split}/bad_by_{filter}.csv           (blacklists read by training)
```

Manifest rows (JSON Lines, UTF-8):
```json
{"audio_filepath": "/home/jovyan/asr-shared/csiargka/cache/datasets/hungarian/datatang_asr_2/data/hungarian_train_clips/000123.wav",
 "audio_source": "/home/jovyan/asr-data-segr/5th_lang/DataTang/data/category/G00001/G00001S0001.wav",
 "subject": "G00001", "duration": 4.31, "text": "Raw vendor transcript, may contain [N] tags or digits 25."}
```
- `subject` holds the speaker for 657, 659 and datatang_2. datatang_1 has `session` instead. 657/659 also have `channel`.
- `text` is the **raw** vendor transcript. Training normalizes it on the fly with `preprocessing/normalize.py::normalize`: NFC, unified quotes and dashes, speaker tags and `~` removed, `[...]`, `(...)` and `<...>` notes removed, **digits verbalized with `num2words(lang='hu')`**, spaces around punctuation.
- Durations are mostly ≤ 30 s. Training drops < 1 s and > 30 s via the `duration` blacklist anyway.

Clip counts and hours: run `python preprocessing/scan.py` on the box that has the data (paths are hard-coded to the Kubeflow layout). At about 9,000 clips/hour on 4×RTX 3090 (2 judge workers), that tells you how long the job will take.

### 2.3 Which manifest to judge

Judge the **full unsplit manifest** (`hungarian.json`, or `hungarian_train.json` if it was never renamed). Speaker splits are derived from it, and the blacklist matches by `audio_filepath`, so it applies to every split. The bridge script finds whichever of the two exists.

### 2.4 Getting the data onto the judge machine

The judge needs to **read the clips**. Only the processed clips are needed, not the raw vendor data. Choose one:
- **(a) Same filesystem:** the new machine mounts `/home/jovyan/asr-shared/...` at the same path. Nothing to do.
- **(b) Different path:** copy or mount the `hungarian/{dataset}/data/` folders plus `manifests/` to e.g. `/scratch/hungarian/`. Use `rsync -a --info=progress2` and keep the `{dataset}/data/hungarian_train_clips/...` structure. The bridge writes `audio_path` relative to the original root, and the judge resolves it with `--audio-root /scratch/hungarian`. The `id` stays the original absolute Kubeflow path, so the blacklist still matches on the training machine.

---

## 3. Hardware and models

- Judge: `google/gemma-4-12B-it` in bf16, about 24 GB of weights. It does **not** fit on one 24 GB card, so on 24 GB GPUs each judge worker uses 2 GPUs (tensor parallel). On 40/48/80 GB GPUs one GPU per worker is enough.
- Ear: `openai/whisper-large-v3`, about 3 GB, small. It can share a GPU with a judge worker.
- Disk: about 46 GB of model weights in the HF cache (`HF_HOME`). Models download on the first server start. Set `HF_TOKEN` if Gemma requires accepting its license or to speed things up.
- Compute capability: bf16 needs **Ampere or newer** (RTX 30xx, A100, A6000, L40, H100, ...). On Turing or Volta (Titan RTX, V100, 2080 Ti) set `DTYPE=float16`. That combination was never tested and may produce garbage or overflow, so check the smoke test carefully. fp8 KV cache is refused by the start script on Ampere.
- Tested software: Python 3.12, vLLM 0.34.0 (`requirements.lock.txt`), NVIDIA driver 610.57, Ubuntu 22.04.

---

## 4. Setting up the judge

### 4.1 Copy and build the environment
Copy the judge to **local disk** on the GPU machine. Don't run it on the NAS: the 9 GB venv would be slow there, and `run/` + `logs/` would collide if two machines used the same folder.
```bash
BUNDLE=/data-sinno/c.siargkas/projects/asr-judge
cp -a $BUNDLE/judge ~/asr-judge
cd ~/asr-judge
uv venv --python 3.12 .venv                                 # install uv first if missing: curl -LsSf https://astral.sh/uv/install.sh | sh
uv pip install --python .venv/bin/python -r requirements.lock.txt
.venv/bin/python tests/test_run_asr_judge_offline.py        # 47 offline tests, no GPU needed
```
`dicts/` (Hunspell `hu_HU`) and `testdata/` come with the copy and are needed.

### 4.2 Start the servers

Check the layout first with `--dry-run`. Everything is configured through environment variables (see `./start_judge_server.sh --help`). Pass the same variables to `stop_judge_server.sh`.

| GPUs | Suggested layout |
|---|---|
| 4 × 24 GB (original) | `./start_judge_server.sh`: judges on GPUs 0,1 and 2,3 (TP=2); Whisper shares GPU 3 |
| 8 × 24 GB | `GPUS="0 1 2 3 4 5 6 7" GPUS_PER_WORKER=2 ASR_GPUS="3 7" ./start_judge_server.sh`: 4 judges, 2 Whispers (shared GPUs) |
| 8 × ≥40 GB | `GPUS="0 1 2 3 4 5 6" GPUS_PER_WORKER=1 ASR_GPUS=7 ./start_judge_server.sh`: 7 judges, 1 dedicated Whisper (add `ASR_GPUS="6 7"` sharing if Whisper becomes the bottleneck) |
| pre-Ampere | add `DTYPE=float16` |

```bash
cd ~/asr-judge
export HF_HOME=/path/with/50GB/free    # optional
GPUS=... GPUS_PER_WORKER=... ASR_GPUS=... ./start_judge_server.sh --dry-run
GPUS=... GPUS_PER_WORKER=... ASR_GPUS=... ./start_judge_server.sh     # returns once all workers answer (minutes)
cat run/endpoints.txt run/asr_endpoints.txt                            # the pipeline picks these up automatically
```
Logs: `logs/worker_gpu*.log`, `logs/asr_gpu*.log`. If startup fails, the usual cause is another process using GPU memory (`nvidia-smi`).

### 4.3 Smoke test (required)
```bash
.venv/bin/python run_asr_judge.py --manifest testdata/smoke_manifest.jsonl --output-dir smoke_check
```
It must **not** warn about falling back to `blind` mode. Blind mode means the Whisper server was unreachable, and its results are useless. `smoke_check/judgments.jsonl` should have `"reference_source": "asr"`.

Expected verdicts, from the colleague's reference run (small differences are fine):

| id | alignment | category | accepted |
|---|---|---|---|
| `hu_00_correct` | 5 | none | true |
| `hu_01_correct` | 5 | none | true |
| `hu_00_suffix_cut` | 4 | verbatim_mismatch | false |
| `hu_00_wrong_sentence` | 1 (override `gross_mismatch`) | verbatim_mismatch | false |

(The colleague's original smoke clips weren't readable from our account, so `smoke_manifest.jsonl` was rebuilt from readable eval clips. The original list is in `smoke_manifest.original.jsonl`. Five Greek `el_51_*` eval clips are missing for the same reason.)

### 4.4 Throughput knobs

`--concurrency` (default 32) is the number of parallel judge requests in total. Each judge worker serves `MAX_NUM_SEQS=16`, so set roughly 16 × number of judge workers. `--asr-concurrency` (default 24) is the same for Whisper. `--audio-workers` sets the decode threads (default min(8, CPUs)).

---

## 5. The bridge script (`hung-asr` ⇄ `asr-judge`)

`$BUNDLE/judge_bridge.py` has three subcommands. It was tested on synthetic manifests and on the colleague's `eval_out_v4` judgments.

- `export`: hung-asr manifest(s) → judge input. `id` = original `audio_filepath`; `audio_path` = relative to `--orig-root`; `text` = `normalize(text)` with quotes and punctuation spacing tidied (default), or the raw text with `--text raw`.
  - Why normalized: training uses normalized text, and normalization turns digits into words. With raw digits, the judge marks correct clips `itn_number_mismatch` and they get rejected.
- `blacklist`: `judgments.jsonl` (+ `skipped_clips.jsonl`) → `bad_folder/{dataset}/{train,validation}/bad_by_judge.csv`, with a `filepath` column (which is what `prepare.py` reads) plus `text` and `reason`. `--rule lenient` (default) or `--rule strict`. It aborts if any record was judged in blind mode. Skipped clips with `decode_failure`, `audio_silent`, `audio_too_short`, `audio_too_long` or `empty_transcript` are blacklisted too. `missing_file` clips are only reported, because a missing file is a path problem, not bad data.
- `empty`: writes header-only `bad_by_judge.csv` files for datasets you train on but did not judge (e.g. `common_voice fleurs`). `prepare.py` calls `exit()` if a requested filter's CSV is missing for **any** dataset/split.

The script lives in the bundle at **`/data-sinno/c.siargkas/projects/asr-judge/judge_bridge.py`**. Run it with the `hung-asr` environment (conda `nemo2`). Tell it where the repo is, because `export` imports `preprocessing/normalize.py` from it:
```bash
HUNG_ASR_REPO=/path/to/hung-asr-aws python /data-sinno/c.siargkas/projects/asr-judge/judge_bridge.py --help
```
Alternatively, copy it into the repo as `preprocessing/judge_bridge.py`; then `HUNG_ASR_REPO` is not needed. `blacklist` and `empty` don't need the repo at all.

---

## 6. Step by step

Variables used below:
```bash
BUNDLE=/data-sinno/c.siargkas/projects/asr-judge
export HUNG_ASR_REPO=~/hung-asr-aws     # the hung-asr repo (for preprocessing/normalize.py)
BRIDGE="python $BUNDLE/judge_bridge.py" # run with the nemo2 env (num2words, transformers)
JUDGE=~/asr-judge                       # local copy of $BUNDLE/judge (servers running, §4)
DATA=/home/jovyan/asr-shared/csiargka/cache/datasets/hungarian   # where <dataset>/manifests and clips are on THIS machine
WORK=~/judge_work                       # judge inputs/outputs (needs a few GB). Use a $BUNDLE subfolder if other machines must see them
```

### 6.1 Export the manifests
```bash
$BRIDGE export --data-root $DATA --out-dir $WORK/judge_in
# --orig-root defaults to the Kubeflow path. Only change it if the manifests' audio_filepath has another prefix.
head -2 $WORK/judge_in/datatang_asr_2.jsonl
```
Check the printed stats. `exported` should be close to the manifest line count. `dropped_empty_text` counts lines whose transcript is empty after normalization (pure tags such as `[N]`). `over_30s` counts clips the judge will skip.

### 6.2 Trial run (required, then report to the user)
```bash
cd $JUDGE
for ds in dataocean_asr_657 dataocean_asr_659 datatang_asr_1 datatang_asr_2; do
  .venv/bin/python run_asr_judge.py --manifest $WORK/judge_in/$ds.jsonl --audio-root $DATA \
      --output-dir $WORK/judge_out/$ds --limit 500 --concurrency 64
done
```
`--audio-root` is required because `audio_path` is relative.

For each dataset, report the following:
- `skipped_clips.jsonl` reasons. **Any `missing_file` means `--audio-root` is wrong.** Stop and fix it.
- distribution of `verdict.alignment_score`, `acoustic_quality`, `error_category`; share `accepted`; count of `gross_mismatch`
- how many the lenient vs strict rule would drop: `$BRIDGE blacklist --judge-root $WORK/judge_out --bad-folder $WORK/bad_folder_trial --rule lenient` (and `--rule strict`)
- 10 random rejected examples: `text` vs `asr_transcript` vs `verdict.discrepancy_explanation`. Are they really wrong?
- the observed speed (the progress bar shows clips/s) and the estimated total time

Quick stats one-liner:
```bash
python - "$WORK" <<'EOF'
import json, collections, glob, sys
for f in sorted(glob.glob(f'{sys.argv[1]}/judge_out/*/judgments.jsonl')):
    r = [json.loads(l) for l in open(f)]
    c = lambda k: collections.Counter(x['verdict'][k] for x in r)
    print(f, len(r), 'accepted=%.0f%%' % (100 * sum(x['accepted'] is True for x in r) / max(len(r), 1)))
    print('  align', sorted(c('alignment_score').items()), '\n  quality', dict(c('acoustic_quality')), '\n  category', dict(c('error_category')))
EOF
```
Things to watch for in the trial:
- Many `verbatim_mismatch` flags on correct-looking clips with fillers (`ööö`, `hmm`) or tags: the vendor transcription conventions differ from what the judge expects. Consider `--text raw` vs `normalized`, or accept it and use the lenient rule.
- Many `itn_number_mismatch`: numbers are left over in the judge text. Check the export.
- `truncated_start_or_end` on segmented clips (659, datatang_1): the cutting is tight. This is informative, but lenient does not drop it.

**Agent: stop here and wait for the user** to choose the rule (lenient/strict) and to confirm the full run.

### 6.3 Full run
Run in `tmux`, because the pipeline does not survive closing the terminal; the servers do. The run is resumable, so the same command continues after the 500 trial clips.
```bash
tmux new -s judge
cd $JUDGE
for ds in dataocean_asr_657 dataocean_asr_659 datatang_asr_1 datatang_asr_2; do
  .venv/bin/python run_asr_judge.py --manifest $WORK/judge_in/$ds.jsonl --audio-root $DATA \
      --output-dir $WORK/judge_out/$ds --concurrency 64 --no-progress 2>&1 | tee -a $WORK/judge_$ds.log
done
```
After it finishes, rerun the same loop once more. That retries `failed_clips`, and is a no-op if everything is done. Check that `wc -l judgments.jsonl` + `wc -l skipped_clips.jsonl` ≈ `wc -l judge_in/<ds>.jsonl` for each dataset.

Stop the servers when done: `cd $JUDGE && GPUS=... ASR_GPUS=... ./stop_judge_server.sh` (`--force` if they are stale).

### 6.4 Build the blacklists
```bash
$BRIDGE blacklist --judge-root $WORK/judge_out --bad-folder $WORK/bad_folder --rule lenient
# plus header-only files for every OTHER dataset you will train with while using the judge filter:
$BRIDGE empty --bad-folder $WORK/bad_folder --datasets common_voice fleurs massive voxpopuli yodas
```
This writes `$WORK/bad_folder/{dataset}/{train,validation}/bad_by_judge.csv`. The test split is not written on purpose (see §7).

You can change the threshold later without GPUs. Either rerun `blacklist` with the other `--rule`, or use the judge's own `--rebuild-accepted --accept-max-wer hu=0.10` and then `--rule strict`.

### 6.5 Deliver to the training machine
Copy the CSVs into the training `bad_folder` (`{dataset_path}/hungarian/bad_folder/` = `/home/jovyan/asr-shared/csiargka/cache/datasets/hungarian/bad_folder/` on Kubeflow):
```bash
rsync -a $WORK/bad_folder/ <kubeflow>:/home/jovyan/asr-shared/csiargka/cache/datasets/hungarian/bad_folder/
```
This only adds `bad_by_judge.csv` files and does not touch the existing `bad_by_{duration,length,ratio,text}.csv`. Also keep `$WORK/judge_out/` (about 1 KB per clip): it holds the corrections and transcripts and can be reused.

---

## 7. Using it in training

```bash
torchrun --standalone --nproc_per_node=4 speechLM_utils/train.py --exp 0 \
    --datasets dataocean_asr_657 dataocean_asr_659 datatang_asr_1 datatang_asr_2 \
    --filters duration length text judge
```
- `prepare.py::get_data` loads `bad_folder/{dataset}/{split}/bad_by_judge.csv` for train and validation and drops rows whose `audio_filepath` matches `filepath`. The match is exact string equality, so the manifests on the training machine must still have the original absolute paths.
- **Every** dataset in `--datasets` needs a `bad_by_judge.csv` for train and validation (empty is fine). Otherwise `prepare.py` calls `exit()`.
- **Test sets are not filtered with the judge.** The accept rule relies on agreement with Whisper large-v3, which is also the baseline in `evaluations/fair_eval.py`. Filtering test clips by Whisper agreement would favour Whisper in the comparison. The fair-eval pipeline loads test with `filters=None` anyway.
- Later option: `suggested_correction` in `judgments.jsonl` could be used to *fix* transcripts instead of dropping them. That is not implemented; treat it as future work.

---

## 8. Checklist / things to verify (not confirmed when this was written)

- [ ] GPU type and memory on the new machine (`nvidia-smi`). Ampere or newer for bf16; adjust `GPUS_PER_WORKER` to the memory.
- [ ] The processed clips are readable from the new machine (§2.4), and the manifests use the prefix `/home/jovyan/asr-shared/csiargka/cache/datasets/hungarian/` (`head -1 .../manifests/hungarian.json`).
- [ ] Each local dataset's full manifest exists as `hungarian.json` or `hungarian_train.json`, and the constructors finished (`python preprocessing/full.py` audit; see `$BUNDLE/readme_loading.md`).
- [ ] The HF cache has about 50 GB free and the Gemma 4 license is accepted for the `HF_TOKEN` account.
- [ ] The smoke test runs in `asr` mode, not `blind`.
- [ ] Trial results have been reviewed by the user before the full run.
- [ ] `dataocean_asr_659`: its constructor only processes the channel folders listed before `C1`. Check which channel the clips come from before judging (see `$BUNDLE/readme_loading.md` §3.3).

## 9. Reference: judge CLI options worth knowing

| Option | Purpose |
|---|---|
| `--limit N` | process only N new clips |
| `--audio-root DIR` | base for relative `audio_path` |
| `--concurrency N` / `--asr-concurrency N` | parallel judge / Whisper requests |
| `--accept-max-wer hu=0.05` | strict-accept WER threshold (3 % → 48 % of correct kept / 0.6 % of errors pass; 10 % → 75 % / 7.2 %) |
| `--accept-min-confidence N` | default 4 |
| `--rebuild-accepted --output-dir D` | re-cut `accepted.jsonl` offline with new thresholds |
| `--retry-skipped` | retry clips in `skipped_clips.jsonl` (after fixing paths) |
| `--max-audio-seconds` | default 30. Gemma's audio input is limited to 30 s, so do not raise it |
| `--no-progress` | plain logs instead of the progress bar |

Colleague's README (full CLI and server reference): `$BUNDLE/judge/README.md`. Its paths say `/data/g.vamvouk/asr-judge`; read them as your local copy.
