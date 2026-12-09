"""Whisper fine-tuning baseline (whisper_ft/): collator, trainable-parameter modes, training arguments
and export. Uses a tiny randomly initialized Whisper, so nothing is downloaded."""
import json

import numpy as np
import pytest
import torch
from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

from whisper_ft import train as wt
from whisper_ft.collator import WhisperCollator

SOT, PAD, EOS = 1, 0, 2


class FakeTokens:
    def __init__(self, input_ids, attention_mask):
        self.input_ids, self.attention_mask = input_ids, attention_mask


class FakeTokenizer:
    """Whitespace tokenizer that mimics WhisperTokenizer's <sot> ... <eos> wrapping and padding."""

    def __init__(self, add_prefix=True):
        self.add_prefix = add_prefix

    def __call__(self, texts, return_tensors, padding, truncation, max_length):
        rows = [([SOT] if self.add_prefix else []) + [10 + len(w) for w in t.split()] + [EOS] for t in texts]
        rows = [r[:max_length] for r in rows]
        width = max(map(len, rows))
        ids = torch.tensor([r + [PAD] * (width - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
        return FakeTokens(ids, mask)


def tiny_whisper():
    config = WhisperConfig(vocab_size=64, num_mel_bins=80, d_model=16, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                           decoder_ffn_dim=32, max_source_positions=1500, max_target_positions=32,
                           decoder_start_token_id=SOT, pad_token_id=PAD, bos_token_id=SOT, eos_token_id=EOS)
    return WhisperForConditionalGeneration(config)


def instances():
    rng = np.random.default_rng(0)
    return [{"audio": {"array": rng.standard_normal(16000).astype(np.float32)}, "reference": "egy kettő három"},
            {"audio": {"array": rng.standard_normal(8000).astype(np.float32)}, "reference": "négy"}]


def collator(**kwargs):
    return WhisperCollator(WhisperFeatureExtractor(feature_size=80), FakeTokenizer(**kwargs), SOT)


def test_collator_pads_audio_to_30s_and_masks_label_padding():
    batch = collator()(instances())
    assert batch["input_features"].shape == (2, 80, 3000)
    assert batch["attention_mask"].shape == (2, 3000)
    assert batch["attention_mask"][1].sum() < batch["attention_mask"][0].sum()
    # <sot> is stripped, padding becomes -100, <eos> stays as the last real label
    assert batch["labels"].tolist() == [[13, 15, 15, EOS], [14, EOS, -100, -100]]


def test_collator_keeps_first_label_when_tokenizer_adds_no_start_token():
    batch = collator(add_prefix=False)(instances())
    assert batch["labels"][0].tolist() == [13, 15, 15, EOS]


def test_collator_truncates_labels_to_the_decoder_context():
    col = collator()
    col.max_label_tokens = 3
    assert col(instances())["labels"].shape[1] == 2  # 3 tokens including the stripped <sot>


def test_collated_batch_trains_a_whisper_model_with_spec_augment():
    model = tiny_whisper()
    wt.configure_spec_augment(model.config)
    model.train()
    loss = model(**collator()(instances())).loss
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("mode", ["full", "decoder", "lora"])
def test_set_trainable_modes(mode):
    model = wt.set_trainable(tiny_whisper(), mode, lora_r=4)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    if mode == "full":
        assert trainable == {n for n, p in tiny_whisper().named_parameters() if p.requires_grad}
        assert any(".encoder." in n for n in trainable)
    elif mode == "decoder":
        assert not any(".encoder." in n for n in trainable)
        assert any(".decoder." in n for n in trainable)
    else:
        assert all("lora_" in n for n in trainable)
        assert any(".encoder." in n for n in trainable) and any(".decoder." in n for n in trainable)


def test_export_merges_lora_into_plain_whisper_weights(tmp_path):
    model = wt.set_trainable(tiny_whisper(), "lora", lora_r=4)
    for name, parameter in model.named_parameters():  # lora_B starts at zero: make the adapter matter
        if "lora_B" in name:
            torch.nn.init.normal_(parameter)
    model.eval()
    batch = collator()(instances())
    with torch.no_grad():
        expected = model(**batch).logits

    class Processor:
        def save_pretrained(self, out_dir):
            self.saved_to = out_dir

    processor = Processor()
    out_dir = wt.export(model, processor, str(tmp_path / "best"))
    reloaded = WhisperForConditionalGeneration.from_pretrained(out_dir).eval()
    assert processor.saved_to == out_dir
    assert not any("lora" in n for n in reloaded.state_dict())
    with torch.no_grad():
        assert torch.allclose(reloaded(**batch).logits, expected, atol=1e-4)


def test_training_arguments_follow_the_shared_config_unless_overridden(tmp_path):
    shared = {"per_device_train_batch_size": 4, "gradient_accumulation_steps": 4, "max_steps": 45000,
              "warmup_steps": 500, "eval_steps": 500, "save_steps": 500, "weight_decay": 0.01,
              "bf16": False, "generation_config": {"num_beams": 1}}  # the last two must not leak through
    args = wt.parse_args(["--datasets", "fleurs", "--precision", "fp32", "--max_steps", "100"])
    training_args = wt.build_training_arguments(args, shared, str(tmp_path), 1e-5)
    assert training_args.max_steps == 100
    assert training_args.per_device_train_batch_size == 4
    assert training_args.gradient_accumulation_steps == 4
    assert training_args.eval_steps == training_args.save_steps == 500
    assert training_args.metric_for_best_model == "eval_wer" and training_args.load_best_model_at_end
    assert training_args.learning_rate == 1e-5


def test_wer_metrics_skip_empty_references():
    metrics = wt.wer_metrics(["jó napot", ""], ["jó napot", "zaj"])
    assert metrics["wer"] == 0.0 and metrics["n_wer"] == 0.0


def test_effective_batch_matches_the_dual_fusion_run_on_fewer_gpus(tmp_path):
    shared = {"per_device_train_batch_size": 4, "gradient_accumulation_steps": 4, "max_steps": 10}
    # Dual-Fusion: 4 x 4 x 4 GPUs = 64. On 2 GPUs the accumulation doubles ...
    args = wt.parse_args(["--datasets", "fleurs", "--precision", "fp32"])
    training_args = wt.build_training_arguments(args, shared, str(tmp_path), 1e-5, world_size=2)
    assert training_args.gradient_accumulation_steps == 8
    # ... or a bigger per-device batch takes its place
    args = wt.parse_args(["--datasets", "fleurs", "--precision", "fp32", "--per_device_train_batch_size", "16"])
    training_args = wt.build_training_arguments(args, shared, str(tmp_path), 1e-5, world_size=2)
    assert (training_args.per_device_train_batch_size, training_args.gradient_accumulation_steps) == (16, 2)
    # an explicit accumulation is kept as given
    args = wt.parse_args(["--datasets", "fleurs", "--precision", "fp32", "--gradient_accumulation_steps", "3"])
    assert wt.build_training_arguments(args, shared, str(tmp_path), 1e-5, world_size=2).gradient_accumulation_steps == 3


def test_effective_batch_that_cannot_be_matched_is_an_error():
    values = {"per_device_train_batch_size": 24}
    with pytest.raises(ValueError, match="effective batch 64"):
        wt.match_effective_batch(values, {"per_device_train_batch_size": 4, "gradient_accumulation_steps": 4}, 4, 2)


def test_split_overlaps_counts_audio_listed_in_two_split_manifests(tmp_path):
    from whisper_ft.check_data import is_local, split_overlaps

    def manifest(name, clips):  # local sets: every split points into the same train_clips folder
        path = tmp_path / name
        path.write_text("".join(json.dumps({"audio_filepath": f"/d/hungarian_train_clips/{c}.wav"}) + "\n"
                                for c in clips), encoding="utf-8")
        return str(path)

    splits = {"train": manifest("train.json", [0, 1, 2]), "validation": manifest("val.json", [3]),
              "test": manifest("test.json", [4, 5])}
    assert set(split_overlaps(splits).values()) == {0}
    # the unsplit manifest used as train holds the validation and test clips too
    leaky = {**splits, "train": manifest("full.json", range(6))}
    assert split_overlaps(leaky) == {("test", "train"): 2, ("test", "validation"): 0, ("train", "validation"): 1}
    assert is_local("datatang_asr_1") and is_local("dataocean_asr_657") and not is_local("fleurs")


def test_splitter_reads_plainly_named_split_files_of_local_sets(tmp_path, monkeypatch):
    pytest.importorskip("pandas")  # preprocessing/split.py imports it; not in tests/requirements.txt
    from config.parser import Parser
    from preprocessing.split import splitter

    conf = Parser()
    conf.get_args()
    monkeypatch.setenv("ASR_PATH_MAP", f"{conf.dataset_path}={tmp_path}")
    folder = tmp_path / conf.language / "datatang_asr_2" / "manifests"
    folder.mkdir(parents=True)

    def resolve():
        return {split: files.get("datatang_asr_2", "").rsplit("/", 1)[-1]
                for split, files in splitter().split(datasets=["datatang_asr_2"]).items()}

    lang = conf.language
    for name in (f"{lang}.json", f"{lang}_train.json", "notes.txt", "all.tmp"):
        (folder / name).write_text("")
    # a lone {language}_train.json is the constructor's unsplit output: never the train split
    assert resolve() == {"train": "", "validation": "", "test": ""}
    for split in ("validation", "test"):
        (folder / f"{lang}_{split}.json").write_text("")
    assert resolve() == {s: f"{lang}_{s}.json" for s in ("train", "validation", "test")}
    # files named after the split type win
    for split in ("train", "validation", "test"):
        (folder / f"{lang}_{split}_{conf.split_type}.json").write_text("")
    assert resolve() == {s: f"{lang}_{s}_{conf.split_type}.json" for s in ("train", "validation", "test")}


def test_wandb_falls_back_to_offline_when_the_server_is_unreachable(monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    calls = []

    class FakeWandb:
        @staticmethod
        def init(**kwargs):
            calls.append(kwargs)
            if kwargs.get("mode") != "offline":
                raise ConnectionError("<html>blocked by the web filter</html>")
            return "offline-run"

    assert wt.init_wandb(FakeWandb, project="p") == "offline-run"
    assert calls == [{"project": "p"}, {"project": "p", "mode": "offline"}]
    assert wt.os.environ["WANDB_MODE"] == "offline"
