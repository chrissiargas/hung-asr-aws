#!/usr/bin/env bash
# Evaluate a fine-tuned Whisper (whisper_ft/train.py) on the frozen test manifests that
# run_fair_eval.sh built, then compare it with the Dual-Fusion run and with zero-shot Whisper.
# The manifests are never rebuilt here: every system must be scored on the same frozen file.
# Usage:  bash evaluations/run_whisper_ft_eval.sh                 (all datasets below)
#         bash evaluations/run_whisper_ft_eval.sh fleurs yodas    (only the ones you name)
set -euo pipefail

LANG_TAG=hungarian
# <run>/best, or any <run>/checkpoint-N of a full/decoder run (see whisper_ft/train.py)
FT_MODEL=${FT_MODEL:-/home/jovyan/asr-shared/csiargka/cache/checkpoints/whisper_ft_checkpoints/MACHINE/whisper-large-v3_full/DATASETS@DATETIME/best}   # or FT_MODEL=... bash evaluations/run_whisper_ft_eval.sh
FT_TAG=${FT_TAG:-ft_full}        # names the output folder: whisper_${FT_TAG}_${DECODING}
DECODING=${DECODING:-plain}      # plain = the controlled comparison | whisper_standard | penalized | legacy
MODEL_RUN=dual_fusion_plain      # Dual-Fusion run folder to compare against (same decoding for a controlled result)
ZERO_SHOT_RUN=whisper_plain      # zero-shot Whisper run folder to compare against
if (( $# )); then DATASETS=("$@"); else DATASETS=(common_voice fleurs massive voxpopuli yodas); fi
# one process per visible GPU (4 on the Kubeflow box, 2 on a space notebook); NPROC=... overrides
NPROC=${NPROC:-$(nvidia-smi -L 2>/dev/null | wc -l)}
(( NPROC > 0 )) || { echo "no GPU visible (nvidia-smi -L); set NPROC" >&2; exit 1; }

[[ -f "${FT_MODEL}/config.json" ]] || { echo "no model at ${FT_MODEL}; edit FT_MODEL" >&2; exit 1; }

for ds in "${DATASETS[@]}"; do
    manifest="manifests/${LANG_TAG}_${ds}_test.jsonl"
    runs="runs/${LANG_TAG}_${ds}_test"
    ft_out="${runs}/whisper_${FT_TAG}_${DECODING}"
    echo "=================== ${ds} ==================="
    [[ -f "$manifest" ]] || { echo "missing ${manifest}; build it with run_fair_eval.sh first" >&2; exit 1; }

    # The fine-tuned model learned the training convention (numbers spelled out), so it is scored
    # like the Dual-Fusion model: --verbalize_numbers on.
    [[ -f "${ft_out}/predictions.jsonl" ]] || torchrun --standalone --nproc_per_node="$NPROC" \
        evaluations/fair_inference.py \
        --manifest "$manifest" --out "$ft_out" --model_name "$FT_MODEL" \
        --decoding "$DECODING" --verbalize_numbers on

    # --verbalize on scores both runs against the same references.
    for other in "$MODEL_RUN" "$ZERO_SHOT_RUN"; do
        if [[ -f "${runs}/${other}/predictions.jsonl" ]]; then
            python evaluations/fair_eval.py compare "${runs}/${other}" "$ft_out" --verbalize on \
                | tee "${runs}/compare_${other}_vs_whisper_${FT_TAG}_${DECODING}.txt"
        else
            echo "skipping the comparison with ${other}: no finished run in ${runs}"
        fi
    done
done

# One table for the paper:
#   python evaluations/collect_results.py runs/${LANG_TAG}_*_test \
#       --model ${MODEL_RUN} --whisper whisper_${FT_TAG}_${DECODING} --bootstrap
