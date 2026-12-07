# Fine-tuned Whisper on space (2 × B300 per notebook)

How to train and evaluate the `whisper_ft/` baseline on the space notebooks. The general guide is
`whisper_ft/README.md`; this file only covers what is different on space. Run each command on one line
(long pasted lines get split).

**The trick:** every path in the configs, manifests and blacklists starts with
`/home/jovyan/asr-shared/csiargka/...` (the old Kubeflow box). A symlink makes that path point to
`/data/sdp-asr-segr/common` on every notebook, so nothing has to be rewritten. The frozen test manifests
also stay byte-identical, which `fair_eval` checks with a sha256.

| What | Where |
| --- | --- |
| this repo | `$B/projects/hung-asr` (`$HREPO`) |
| Python env | `$B/venvs/hung-asr` (`$V`), uv venv, Python 3.12, `whisper_ft/requirements-space.txt` |
| datasets | `/data/sdp-asr-segr/common/datasets/hungarian` (seen as `/home/jovyan/asr-shared/csiargka/cache/datasets/hungarian`) |
| Whisper weights | `$B/hf` (seen as the config's `hf_cache`) |
| checkpoints | `$B/cache/checkpoints/whisper_ft_checkpoints/space/...` |
| logs | `$B/logs/` |

`B=/data/sdp-asr-segr/common/csiargka`. Everything in this table is on `/data`, so it is shared by all
notebooks and survives restarts. The `/home/jovyan` link does **not**: redo step 2 after every restart.

## 0. Bring over from the old box (once)

The training must see the same data as the Dual-Fusion run, so first find that run's settings:
`--exp`, `--datasets` and `--filters`. The datasets are in its run folder name. Then copy over:

| What | From (old box) | To (space) |
| --- | --- | --- |
| the config of that `--exp` (not in git) | `config/my_config_exp<N>.yaml` | `$HREPO/config/` |
| frozen test manifests | `<old repo>/manifests/` | `$HREPO/manifests/` |
| finished test runs (Dual-Fusion, zero-shot Whisper) | `<old repo>/runs/` | `$HREPO/runs/` |
| every dataset of the run that is not on space yet (public sets) | `.../datasets/hungarian/<dataset>/` | `/data/sdp-asr-segr/common/datasets/hungarian/<dataset>/` |
| their blacklists | `.../datasets/hungarian/bad_folder/<dataset>/` | `.../hungarian/bad_folder/<dataset>/` |

Step 2's check lists exactly what is still missing, so you can run it first and copy only that.

## 1. Once on space (any notebook)

Repo (same GitHub token procedure as for asr-judge-aws):
```bash
cd /data/sdp-asr-segr/common/csiargka/projects && git clone https://github.com/chrissiargas/hung-asr-aws.git hung-asr
```

Env file `nano /data/sdp-asr-segr/common/csiargka/hung-asr.env`:
```bash
source /data/sdp-asr-segr/common/csiargka/asr-judge.env     # certificates, proxy, HF_HUB_OFFLINE, uv dirs
export B=/data/sdp-asr-segr/common/csiargka
export HREPO=$B/projects/hung-asr V=$B/venvs/hung-asr
export PATH=$V/bin:$PATH                                     # python / torchrun / pytest of this venv
export WANDB_API_KEY=<your key>
# the Dual-Fusion run to match (step 0)
export EXP=2 DS="common_voice fleurs massive voxpopuli yodas" FILTERS="duration length text"
```
```bash
source /data/sdp-asr-segr/common/csiargka/hung-asr.env
```

Python env. Torch comes from the shared uv cache (the judge venv's CUDA 13 build), so it is not
downloaded again:
```bash
uv venv --python 3.12.12 --python-preference only-managed $V
```
```bash
uv pip install --python $V/bin/python -r $HREPO/whisper_ft/requirements-space.txt
```
```bash
cd $HREPO && python -m pytest tests/test_whisper_ft.py -q
```
Expect `12 passed`.

Links on `/data` that make the old config paths work. Look first:
```bash
ls -ld $B/cache/datasets $B/cache/huggingface
```
If both say `No such file or directory`:
```bash
ln -s /data/sdp-asr-segr/common/datasets $B/cache/datasets && ln -s $B/hf $B/cache/huggingface
```
If one of them exists as a real folder, do not link; send me the `ls -ld` output.

## 2. Every new notebook (and after every restart)

```bash
source /data/sdp-asr-segr/common/csiargka/hung-asr.env && echo "source $B/hung-asr.env" >> ~/.bashrc
```
```bash
ls -la /home/jovyan 2>&1 | head -5
```
If `/home/jovyan/asr-shared` does not exist yet:
```bash
mkdir -p /home/jovyan && ln -sfn /data/sdp-asr-segr/common /home/jovyan/asr-shared
```
Check that the data resolves exactly as training will see it. This takes seconds and reads no audio:
```bash
cd $HREPO && python whisper_ft/check_data.py --exp $EXP --datasets $DS --filters $FILTERS
```
It must end with `all checks passed`. Each `FAIL` line names the missing file (see the table at the end).

## 3. Smoke run (about 10 minutes, nothing is logged to W&B)

20 steps with an evaluation at steps 10 and 20 on 20 clips per dataset. This covers data loading, both GPUs,
generation, checkpointing and the export of `best/`:
```bash
cd $HREPO && WANDB_MODE=disabled torchrun --standalone --nproc_per_node=2 whisper_ft/train.py --exp $EXP --datasets $DS --filters $FILTERS --machine smoke --max_steps 20 --eval_steps 10 --iters 20
```
Check the end of the output: `eval_wer` was printed twice, and `best checkpoint: ...` and
`evaluate with: --model_name .../best` appear. Then delete it:
```bash
rm -rf $B/cache/checkpoints/whisper_ft_checkpoints/smoke
```

## 4. Full training

One notebook (both GPUs) per training run. The arguments go into `A` so the command stays short:
```bash
A="--exp $EXP --datasets $DS --filters $FILTERS --machine space" && mkdir -p $B/logs
```
```bash
cd $HREPO && nohup torchrun --standalone --nproc_per_node=2 whisper_ft/train.py $A --train full --per_device_train_batch_size 16 --per_device_eval_batch_size 32 > $B/logs/wft_full.log 2>&1 &
```
- **Batch.** The Dual-Fusion run used 4 GPUs × 4 per device × 4 accumulation = 64 clips per optimizer
  step. Here the gradient accumulation is computed so the product stays 64:
  16 × 2 accumulation × 2 GPUs. The log prints `"effective_batch_size": 64`; check it. If that run used
  another number of GPUs, add `--reference_gpus <n>`.
- **Memory.** Full fine-tuning at 16 per device fits easily in 275 GB. Look at `nvidia-smi`: below
  ~120 GB per GPU, `--per_device_train_batch_size 32` (accumulation 1) is faster and gives the same result.
  On an OOM, use 8 (accumulation 4).
- **Eval batch.** `--per_device_eval_batch_size` does not change any number (every input is padded to 30 s).
  It only makes the validation at every 500 steps faster.
- **`--machine space`** names the run folder, so the run can be resumed from any notebook.

A second notebook can train another variant at the same time. Use another log file:
`--train decoder` (encoder frozen) or `--train lora`.

## 5. Monitor (any notebook)

```bash
tail -f $B/logs/wft_full.log
```
(Ctrl-C stops only `tail`.) The tqdm bar shows steps done, speed and the remaining time.
```bash
grep -o "'eval_wer': [0-9.]*" $B/logs/wft_full.log | tail
```
```bash
pgrep -af whisper_ft/train.py; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv
```
W&B: project `Hungarian-ASR`, run `<date>-WhisperFT-full-Exp:<N>`.

Training stops at `max_steps`, or earlier when `eval_wer` has not improved for 15 evaluations. It then
writes `<run>/best/` and the log ends with `evaluate with: --model_name <run>/best`.

## 6. Stop and resume

```bash
pkill -f whisper_ft/train.py
```
The run folder name ends in `@<MonDD_HH-MM>` (printed as `run dir:` at the start of the log). To resume from
its last checkpoint, use the same `A` and `--train`:
```bash
cd $HREPO && nohup torchrun --standalone --nproc_per_node=2 whisper_ft/train.py $A --train full --per_device_train_batch_size 16 --per_device_eval_batch_size 32 --restart false --datetime <MonDD_HH-MM> >> $B/logs/wft_full.log 2>&1 &
```

## 7. Evaluate

This needs `manifests/` and `runs/` from step 0. The script uses one process per visible GPU:
```bash
R=$B/cache/checkpoints/whisper_ft_checkpoints/space/whisper-large-v3_full && ls $R
```
```bash
cd $HREPO && FT_MODEL=$R/<folder from ls>/best bash evaluations/run_whisper_ft_eval.sh
```
Then follow `whisper_ft/README.md` 3c for the table. Other variants: `FT_TAG=ft_decoder`, with `R` ending in
`_decoder`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| check: `no folder .../<dataset>/manifests` | the dataset is not on space: copy it (step 0) |
| check: `no validation manifest` for a dataocean/datatang set | its `hungarian_{train,validation,test}_default.json` files are missing: copy them from the old box (do not set `splitting: true`) |
| check: `first audio file resolves` FAIL | the manifest's path prefix is not `/home/jovyan/asr-shared/...`: send me the printed path |
| check: blacklist FAIL | copy `bad_folder/<dataset>/` from the old box, or rerun `preprocessing/irregularities.py` for that dataset |
| check: `openai/whisper-large-v3 in the HF cache of my_config.yaml` FAIL | the `$B/cache/huggingface` link of step 1 is missing |
| `We couldn't connect to 'https://huggingface.co'` | same as above; `HF_HUB_OFFLINE=1` comes from asr-judge.env |
| hangs at `wandb.init`, or W&B SSL errors | `export WANDB_MODE=offline`, restart; later `wandb sync $HREPO/wandb/offline-run-*` |
| `Bus error`, `DataLoader worker ... killed`, NCCL `shm` errors | `/dev/shm` is too small (`df -h /dev/shm`): add `--dataloader_num_workers 1` and `export NCCL_SHM_DISABLE=1` |
| `CUDA out of memory` | `--per_device_train_batch_size 8` |
| `cannot reach the Dual-Fusion effective batch` | pick a per-device batch that divides the number printed |
| `There were missing keys in the checkpoint model loaded: ['proj_out.weight']` | harmless: `proj_out` is tied to the token embedding |
| import or torch errors from transformers | send me the traceback (torch 2.14 + transformers 4.53.3 is the one untested combination here) |
