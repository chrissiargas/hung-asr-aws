"""Fine-tune Whisper on the same data as the Dual-Fusion model, as a trained baseline for the fair evaluation.

  torchrun --standalone --nproc_per_node=4 whisper_ft/train.py --exp 2 --train full \
      --datasets common_voice fleurs massive voxpopuli yodas --filters duration length text

Use the same --exp, --datasets and --filters as the Dual-Fusion run you compare against. The data
(splits, blacklists, text normalization, interleaving, validation subsample size) comes from the same
`make_data_module` call as speechLM_utils/train.py, and the step budget, effective batch size, eval/save
cadence and early stopping default to the `dual_fuse_args.training_args` of that config.

--train full      all weights (the strongest baseline; needs roughly 25 GB for weights+grads+AdamW alone)
--train decoder   encoder frozen, like Dual-Fusion's frozen Whisper encoder (decoder vs. LLM comparison)
--train lora      LoRA on encoder and decoder, merged into plain Whisper weights on export

Resume:   ... --restart false --machine <host> --datetime <MonDD_HH-MM>
Output:   ~/{checkpoint_path}/whisper_ft_checkpoints/{machine}/{model}_{train}/{datasets}@{date}/
          best/ holds the best-validation-WER model plus the processor; pass it to
          evaluations/fair_inference.py --model_name (see evaluations/run_whisper_ft_eval.sh).
          full/decoder: every checkpoint-N can be evaluated the same way.
          lora: merge a checkpoint first with  --export_checkpoint <run>/checkpoint-N
"""
import argparse
import json
import os
import random
import socket
import sys
from datetime import datetime
from os.path import abspath, dirname, join

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from speechLM_utils.environment import set_environment

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
set_environment()

import jiwer
import numpy as np
import torch
from transformers import (EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperForConditionalGeneration, WhisperProcessor)

from evaluations import fair_eval as fe
from whisper_ft.collator import WhisperCollator

CHECKPOINT_FOLDER = "whisper_ft_checkpoints"
WHISPER_LANGUAGES = {"hungarian": "hu", "greek": "el"}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
DEFAULT_LR = {"full": 1e-5, "decoder": 1e-5}  # lora: dual_fuse_args.lora_lr
# training_args keys taken from the Dual-Fusion config so both systems get the same budget
SHARED_TRAINING_KEYS = ("per_device_train_batch_size", "gradient_accumulation_steps", "max_steps",
                        "num_train_epochs", "warmup_steps", "lr_scheduler_type", "weight_decay",
                        "eval_steps", "save_steps", "save_total_limit", "logging_steps",
                        "per_device_eval_batch_size", "dataloader_num_workers", "dataloader_pin_memory")


def str2bool(value):
    return str(value).lower() in ("1", "true", "yes", "y")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", type=int, default=0, help="config of the Dual-Fusion run to match")
    parser.add_argument("--datasets", nargs="+", default=None, help="required, except with --export_checkpoint")
    parser.add_argument("--filters", nargs="+", default=["duration", "length", "text"])
    parser.add_argument("--iters", type=int, default=800, help="validation samples per dataset")
    parser.add_argument("--interleave", type=str2bool, default=True)
    parser.add_argument("--model_name", default="openai/whisper-large-v3")
    parser.add_argument("--train", default="full", choices=["full", "decoder", "lora"])
    parser.add_argument("--lora_r", type=int, default=None, help="default: dual_fuse_args.lora_r")
    parser.add_argument("--lr", type=float, default=None, help="default: 1e-5 (full/decoder), lora_lr (lora)")
    parser.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--gradient_checkpointing", type=str2bool, default=False,
                        help="trade speed for memory")
    # overrides of the Dual-Fusion training_args (default: the value in the config)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=None,
                        help="any value: Whisper input is always 30 s, so it does not change the results")
    parser.add_argument("--eval_steps", type=int, default=None, help="also sets save_steps (smoke tests)")
    parser.add_argument("--dataloader_num_workers", type=int, default=None)
    parser.add_argument("--reference_gpus", type=int, default=4,
                        help="GPUs of the Dual-Fusion run: gradient accumulation is scaled so the effective batch "
                             "(per-device batch x accumulation x GPUs) matches it on another number of GPUs")
    parser.add_argument("--seed", type=int, default=42,
                        help="seeds the validation subsample, so every rank (and every run) gets the same set")
    # run identity, same meaning as in speechLM_utils/train.py
    parser.add_argument("--restart", type=str2bool, default=True, help="false = resume --machine/--datetime")
    parser.add_argument("--machine", default=None)
    parser.add_argument("--datetime", default=None)
    parser.add_argument("--export_checkpoint", default=None,
                        help="only merge this LoRA checkpoint into <checkpoint>-merged and exit")
    return parser.parse_args(argv)


def get_run_dir(conf, args):
    if not args.restart and args.datetime is None:
        raise ValueError("--restart false needs --datetime (and --machine if it was another host)")
    date = datetime.now().strftime("%b%d_%H-%M") if args.restart else args.datetime
    run_dir = join(os.path.expanduser("~"), conf.dual_fuse_args.checkpoint_path, CHECKPOINT_FOLDER,
                   args.machine or socket.gethostname(), f"{args.model_name.rstrip('/').split('/')[-1]}_{args.train}",
                   f"{'+'.join(args.datasets)}@{date}")
    return run_dir, date


def load_whisper(model_name, language, spec_augment=False):
    processor = WhisperProcessor.from_pretrained(model_name, language=language, task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    # generate() builds <|startoftranscript|><|xx|><|transcribe|><|notimestamps|> from these, both for
    # validation during training and when fair_inference.py loads the saved model.
    model.generation_config.language = WHISPER_LANGUAGES.get(language, language)
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.config.use_cache = True
    if spec_augment:
        configure_spec_augment(model.config)
    return model, processor


def configure_spec_augment(config):
    """One frequency and one time mask per utterance, sized like the mean of Dual-Fusion's
    FrequencyMasking(27) / TimeMasking(100). Only active in training mode."""
    config.apply_spec_augment = True
    config.mask_time_prob, config.mask_time_length, config.mask_time_min_masks = 1e-6, 50, 1
    config.mask_feature_prob, config.mask_feature_length, config.mask_feature_min_masks = 1e-6, 13, 1


def set_trainable(model, mode, lora_r=64):
    """Return the model to train: full, encoder-frozen, or wrapped with LoRA adapters."""
    if mode == "full":
        return model
    if mode == "decoder":
        for parameter in model.model.encoder.parameters():
            parameter.requires_grad = False
        return model
    from peft import LoraConfig, get_peft_model

    # same rank / alpha / dropout convention as the Dual-Fusion LLM adapters
    return get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.1, bias="none",
                                            target_modules=LORA_TARGETS))


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())


def make_compute_metrics(tokenizer):
    """eval_wer = raw corpus WER (the Dual-Fusion training metric); eval_n_wer = the harness's N-WER."""

    def compute_metrics(eval_preds):
        predictions, labels = eval_preds
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        hyps = [t.strip() for t in tokenizer.batch_decode(predictions, skip_special_tokens=True)]
        refs = [t.strip() for t in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        return wer_metrics(refs, hyps)

    return compute_metrics


def wer_metrics(refs, hyps):
    metrics = {}
    raw = [(r, h) for r, h in zip(refs, hyps) if r]
    if raw:
        metrics["wer"] = jiwer.wer([r for r, _ in raw], [h for _, h in raw])
        metrics["cer"] = jiwer.cer([r for r, _ in raw], [h for _, h in raw])
    normalized = [(fe.normalize_nwer(r), fe.normalize_nwer(h)) for r, h in zip(refs, hyps)]
    normalized = [(r, h) for r, h in normalized if r]
    if normalized:
        metrics["n_wer"] = jiwer.wer([r for r, _ in normalized], [h for _, h in normalized])
    return metrics


def match_effective_batch(values, shared, reference_gpus, world_size):
    """Set gradient_accumulation_steps so that per-device batch x accumulation x world_size equals the
    Dual-Fusion run's per-device batch x accumulation x reference_gpus. Returns (effective, reference)."""
    reference = (shared.get("per_device_train_batch_size", 8) * shared.get("gradient_accumulation_steps", 1)
                 * reference_gpus)
    per_step = values.get("per_device_train_batch_size", 8) * world_size
    if reference % per_step:
        raise ValueError(f"cannot reach the Dual-Fusion effective batch {reference} with "
                         f"{values.get('per_device_train_batch_size', 8)} per device on {world_size} GPU(s): "
                         f"pick --per_device_train_batch_size so that it divides {reference // world_size}, "
                         f"or pass --gradient_accumulation_steps explicitly")
    values["gradient_accumulation_steps"] = reference // per_step
    return per_step * values["gradient_accumulation_steps"], reference


def build_training_arguments(args, shared, run_dir, learning_rate, world_size=None):
    """`shared` is the Dual-Fusion `training_args` dict; explicit CLI values win over it. With world_size
    given and no explicit --gradient_accumulation_steps, the accumulation keeps the effective batch of the
    Dual-Fusion run (see match_effective_batch)."""
    values = {key: shared[key] for key in SHARED_TRAINING_KEYS if key in shared}
    for key in ("max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
                "per_device_eval_batch_size", "eval_steps", "dataloader_num_workers"):
        if getattr(args, key) is not None:
            values[key] = getattr(args, key)
    if args.eval_steps is not None:
        values["save_steps"] = args.eval_steps  # load_best_model_at_end needs saves on eval steps
    if world_size is not None and args.gradient_accumulation_steps is None:
        match_effective_batch(values, shared, args.reference_gpus, world_size)
    values.setdefault("eval_steps", 500)
    values.setdefault("save_steps", values["eval_steps"])
    checkpointing = {"gradient_checkpointing": True,
                     "gradient_checkpointing_kwargs": {"use_reentrant": False}} if args.gradient_checkpointing else {}
    return Seq2SeqTrainingArguments(
        output_dir=run_dir, logging_dir=run_dir, report_to=["wandb", "tensorboard"],
        learning_rate=learning_rate, optim="adamw_torch",
        bf16=args.precision == "bf16", fp16=args.precision == "fp16",
        eval_strategy="steps", save_strategy="steps",
        load_best_model_at_end=True, metric_for_best_model="eval_wer", greater_is_better=False,
        predict_with_generate=True, generation_num_beams=1, generation_max_length=448,
        remove_unused_columns=False, ddp_find_unused_parameters=False, do_train=True,
        **checkpointing, **values)


def export(model, processor, out_dir):
    """Save plain Whisper weights + processor, loadable by fair_inference.py --model_name."""
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    return out_dir


def export_lora_checkpoint(checkpoint):
    from peft import PeftConfig, PeftModel

    checkpoint = checkpoint.rstrip("/")
    base_name = PeftConfig.from_pretrained(checkpoint).base_model_name_or_path
    with open(join(dirname(checkpoint), "whisper_ft_config.json"), encoding="utf-8") as f:
        language = json.load(f)["language"]
    model, processor = load_whisper(base_name, language)
    out_dir = export(PeftModel.from_pretrained(model, checkpoint), processor, f"{checkpoint}-merged")
    print(f"merged model written to {out_dir}")


def init_wandb(wandb, **kwargs):
    """Start the W&B run; if the server cannot be reached (blocked network, bad key), log offline
    instead of losing the training run. The offline run can be uploaded later with `wandb sync`."""
    try:
        return wandb.init(**kwargs)
    except Exception as error:  # wandb raises CommError / UsageError / AuthenticationError here
        reason = str(error).strip().splitlines()[0][:200] if str(error).strip() else type(error).__name__
        print(f"W&B is not reachable ({type(error).__name__}: {reason}); logging offline under ./wandb/offline-run-*")
        os.environ["WANDB_MODE"] = "offline"
        return wandb.init(mode="offline", **kwargs)


def main():
    args = parse_args()
    if args.export_checkpoint:
        return export_lora_checkpoint(args.export_checkpoint)
    if not args.datasets:
        raise SystemExit("--datasets is required")

    import wandb
    from config.parser import Parser
    from preprocessing.prepare import make_data_module

    rank, world_size, local_rank = fe.dist_info()
    conf = Parser()
    conf.get_args(args.exp)
    df_args = conf.dual_fuse_args
    run_dir, date = get_run_dir(conf, args)
    # check before the (slow) data loading
    has_checkpoint = os.path.isdir(run_dir) and any(d.startswith("checkpoint-") for d in os.listdir(run_dir))
    if not args.restart and not has_checkpoint:
        raise FileNotFoundError(f"nothing to resume in {run_dir}")
    learning_rate = args.lr or DEFAULT_LR.get(args.train, df_args.lora_lr)
    lora_r = args.lora_r or df_args.lora_r

    model, processor = load_whisper(args.model_name, conf.language, spec_augment=df_args.spec_augment)
    model = set_trainable(model, args.train, lora_r)
    trainable, total = count_parameters(model)
    training_args = build_training_arguments(args, df_args.training_args, run_dir, learning_rate, world_size)
    effective_batch = (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
                       * world_size)

    run_config = {**vars(args), "language": conf.language, "learning_rate": learning_rate, "lora_r": lora_r,
                  "normalize": df_args.normalize, "interleave_temperature": df_args.interleave_temperature,
                  "randomize": df_args.randomize, "spec_augment": df_args.spec_augment,
                  "trainable_parameters": trainable, "total_parameters": total, "world_size": world_size,
                  "per_device_train_batch_size": training_args.per_device_train_batch_size,
                  "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
                  "effective_batch_size": effective_batch}
    if rank == 0:
        os.makedirs(run_dir, exist_ok=True)
        print(json.dumps(run_config, indent=2, default=str))
        print(f"run dir: {run_dir}")
        if args.restart:
            with open(join(run_dir, "whisper_ft_config.json"), "w", encoding="utf-8") as f:
                json.dump(run_config, f, indent=2, default=str)
        init_wandb(wandb, entity="chrissiargas-innoetics", project="Hungarian-ASR",
                   name=f"{date}-WhisperFT-{args.train}-Exp:{args.exp}",
                   group=f"{args.model_name.split('/')[-1]}_ft", config=run_config,
                   tags=["whisper_ft", args.train, *args.datasets])

    random.seed(args.seed)  # get_data's validation subsample: same set on every rank
    bad_folder = join(os.path.expanduser("~"), conf.dataset_path, conf.language, "bad_folder")
    dataset = make_data_module(args.datasets, bad_folder, filters=args.filters,
                               micro_data=df_args.micro_data, train_samples=df_args.micro_size,
                               eval_samples=args.iters, do_interleave=args.interleave,
                               temperature=df_args.interleave_temperature, randomize=df_args.randomize,
                               normalize_type=df_args.normalize, exp=args.exp)

    collator = WhisperCollator(processor.feature_extractor, processor.tokenizer,
                               model.config.decoder_start_token_id)
    trainer = Seq2SeqTrainer(
        model=model, args=training_args, data_collator=collator,
        train_dataset=dataset["train"], eval_dataset=dataset["eval"],
        processing_class=processor,  # saved into every checkpoint, so a checkpoint is directly evaluable
        compute_metrics=make_compute_metrics(processor.tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=df_args.early_stopping_patience)])

    trainer.train(resume_from_checkpoint=not args.restart)

    if trainer.is_world_process_zero():
        best_dir = export(trainer.model, processor, join(run_dir, "best"))
        print(f"best checkpoint: {trainer.state.best_model_checkpoint} (eval_wer {trainer.state.best_metric})")
        print(f"evaluate with: --model_name {best_dir}")
        wandb.finish()


if __name__ == "__main__":
    main()
