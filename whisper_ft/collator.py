"""Batch builder for Whisper fine-tuning. Audio goes through the same 30 s policy as the Dual-Fusion
collator and the evaluation harness (first 30 s, log-mel padded to 30 s)."""
from dataclasses import dataclass
from typing import Any, Dict, Sequence

MAX_LABEL_TOKENS = 448  # Whisper's decoder context


@dataclass
class WhisperCollator:
    feature_extractor: Any
    tokenizer: Any  # WhisperTokenizer with language/task set, so labels start with the Whisper prefix
    decoder_start_token_id: int
    audio_column: str = "audio"
    text_column: str = "reference"
    max_label_tokens: int = MAX_LABEL_TOKENS

    def __call__(self, instances: Sequence[Dict]):
        features = self.feature_extractor(
            [x[self.audio_column]["array"] for x in instances], sampling_rate=16000, return_tensors="pt",
            padding="max_length", truncation=True, return_attention_mask=True)
        tokens = self.tokenizer(
            [x[self.text_column] for x in instances], return_tensors="pt",
            padding=True, truncation=True, max_length=self.max_label_tokens)
        labels = tokens.input_ids.masked_fill(tokens.attention_mask.ne(1), -100)
        # The model builds decoder_input_ids by shifting the labels right and prepending
        # <|startoftranscript|>, so that token must not also be the first label.
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]
        return {"input_features": features.input_features,
                "attention_mask": features.attention_mask,  # frame mask, used by SpecAugment
                "labels": labels}
