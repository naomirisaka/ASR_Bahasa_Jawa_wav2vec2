"""Tokenizer, processor, model wav2vec 2.0 + CTC, dan data collator.  [Anggota 2 - Ferdin]

Kontrak dengan tahap lain:
    - vocab dari ``paths.vocab_json`` (dibuat text.build_vocab): [PAD]=0 sebagai blank CTC, "|" pemisah kata
    - input audio dari ``audio.load_segment`` (float32, 16 kHz)
    - konfigurasi dari ``structs.ExperimentConfig`` (checkpoint, mask_time_prob, layerdrop, freeze_feature_encoder)

Referensi: Hugging Face Transformers ``Wav2Vec2CTCTokenizer``, ``Wav2Vec2FeatureExtractor``,
``Wav2Vec2Processor``, ``Wav2Vec2ForCTC``. Catat versi library dan sumber checkpoint untuk laporan Bab 4.3.
"""
from __future__ import annotations

from dataclasses import dataclass

from structs import TARGET_SR, ExperimentConfig, Paths
from text import PAD_TOKEN, UNK_TOKEN, WORD_DELIMITER


def build_processor(paths: Paths, sampling_rate: int = TARGET_SR):
    """TODO(Ferdin): Wav2Vec2CTCTokenizer(paths.vocab_json, unk_token=UNK_TOKEN, pad_token=PAD_TOKEN,
    word_delimiter_token=WORD_DELIMITER) + Wav2Vec2FeatureExtractor(sampling_rate=..., do_normalize=True,
    return_attention_mask=True) -> Wav2Vec2Processor."""
    raise NotImplementedError("model.build_processor belum diimplementasikan (Anggota 2)")


def build_model(cfg: ExperimentConfig, processor):
    """TODO(Ferdin): Wav2Vec2ForCTC.from_pretrained(cfg.checkpoint, vocab_size=len(processor.tokenizer),
    pad_token_id=processor.tokenizer.pad_token_id, ctc_loss_reduction="mean", mask_time_prob=cfg.mask_time_prob,
    layerdrop=cfg.layerdrop, ...); panggil model.freeze_feature_encoder() bila cfg.freeze_feature_encoder."""
    raise NotImplementedError("model.build_model belum diimplementasikan (Anggota 2)")


@dataclass
class DataCollatorCTCWithPadding:
    """TODO(Ferdin): pad ``input_values`` dengan feature extractor dan ``labels`` dengan tokenizer;
    ganti padding label dengan -100 supaya diabaikan oleh CTC loss."""

    processor: object
    padding: bool | str = True

    def __call__(self, features: list[dict]) -> dict:
        raise NotImplementedError("DataCollatorCTCWithPadding belum diimplementasikan (Anggota 2)")
