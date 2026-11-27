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

from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor

from structs import ExperimentConfig, Paths
from text import PAD_TOKEN, UNK_TOKEN, WORD_DELIMITER


def build_processor(paths: Paths, checkpoint: str = ExperimentConfig.checkpoint, vocab_json=None) -> Wav2Vec2Processor:
    """Tokenizer CTC dari ``vocab_json`` (bawaan ``paths.vocab_json``) + feature extractor bawaan ``checkpoint``.

    Feature extractor diambil dari checkpoint, bukan ditulis tangan, karena keduanya beda: XLS-R (layer norm)
    dilatih dengan attention mask, wav2vec2-base (group norm) tidak, jadi inputnya cukup di-pad nol.
    Keduanya 16 kHz dengan ``do_normalize=True`` (z-normalisasi per ujaran).
    Tanpa token <s>/</s>: CTC tidak memakainya, jadi ukuran vocab = isi vocab.json.
    """
    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_json or paths.vocab_json), unk_token=UNK_TOKEN, pad_token=PAD_TOKEN,
        word_delimiter_token=WORD_DELIMITER, bos_token=None, eos_token=None,
    )
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint)
    return Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)


def build_model(cfg: ExperimentConfig, processor: Wav2Vec2Processor) -> Wav2Vec2ForCTC:
    """Encoder pretrained ``cfg.checkpoint`` + lapisan linear CTC baru (diinisialisasi acak, ukuran = vocab).

    Dropout lain mengikuti config checkpoint (0,1 untuk XLS-R 300M dan wav2vec2-base).
    """
    model = Wav2Vec2ForCTC.from_pretrained(
        cfg.checkpoint,
        vocab_size=len(processor.tokenizer),
        pad_token_id=processor.tokenizer.pad_token_id,  # [PAD]=0 sekaligus blank CTC
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,  # segmen yang labelnya lebih panjang dari jumlah frame tidak membuat loss inf
        mask_time_prob=cfg.mask_time_prob,
        layerdrop=cfg.layerdrop,
    )
    if cfg.freeze_feature_encoder:
        model.freeze_feature_encoder()  # CNN feature encoder tidak dilatih ulang (data hanya ±2 jam)
    return model


@dataclass
class DataCollatorCTCWithPadding:
    """Gabungkan sampel ``{"input_values", "labels"}`` beda panjang menjadi satu batch tensor.

    Audio di-pad nol oleh feature extractor (plus ``attention_mask`` bila checkpoint memakainya). Label di-pad oleh
    tokenizer, lalu posisi padding diganti -100 supaya diabaikan CTC loss.
    """

    processor: Wav2Vec2Processor
    padding: bool | str = True

    def __call__(self, features: list[dict]) -> dict:
        batch = self.processor.feature_extractor.pad(
            [{"input_values": f["input_values"]} for f in features], padding=self.padding, return_tensors="pt"
        )
        labels = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], padding=self.padding, return_tensors="pt"
        )
        batch["labels"] = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        return batch
