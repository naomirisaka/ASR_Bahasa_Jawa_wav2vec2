"""Self-check audio.py dan model.py tanpa GPU dan tanpa unduh model (memakai wav2vec2 mini acak).

Jalankan dari root repo:  python tests/test_audio_model.py   (atau: pytest tests)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import audio, data, model, text  # noqa: E402
from structs import ExperimentConfig, Paths, Utterance  # noqa: E402

paths = Paths.from_root(ROOT)
train_df = data.load_manifest(paths, "train")


def _tiny_checkpoint(dirname: str, attention_mask: bool) -> str:
    """Encoder pretrained-only seperti XLS-R (tanpa lm_head), tapi 2 layer kecil."""
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16,) * 7, feat_extract_norm="layer" if attention_mask else "group",
                         do_stable_layer_norm=attention_mask, num_conv_pos_embeddings=16)
    Wav2Vec2Model(cfg).save_pretrained(dirname)
    Wav2Vec2FeatureExtractor(return_attention_mask=attention_mask).save_pretrained(dirname)
    return dirname


def _features(processor, n=3):
    feats = []
    for u in map(Utterance.from_row, train_df.head(n).itertuples()):
        wav = audio.load_segment(u, paths)
        feats.append({"input_values": processor(wav, sampling_rate=16000).input_values[0],
                      "labels": processor.tokenizer(u.text_norm).input_ids})
    return feats


def test_amplitude_normalization_is_noop_for_model():
    fe = Wav2Vec2FeatureExtractor(do_normalize=True)
    wav = audio.load_segment(Utterance.from_row(train_df.iloc[0]), paths)
    a = fe(wav, sampling_rate=16000).input_values[0]
    b = fe(audio.normalize_amplitude(wav), sampling_rate=16000).input_values[0]
    assert np.abs(audio.normalize_amplitude(wav)).max() <= 0.95 + 1e-6
    assert np.allclose(a, b, atol=1e-3), np.abs(a - b).max()


def test_tokenizer_roundtrip_on_train_text():
    with tempfile.TemporaryDirectory() as d:
        proc = model.build_processor(paths, _tiny_checkpoint(d, True))
    tok = proc.tokenizer
    assert len(tok) == len(text.load_vocab(paths.vocab_json)), len(tok)
    assert tok.pad_token_id == 0
    for t in train_df.text_norm:
        ids = tok(t).input_ids
        assert tok.unk_token_id not in ids, t
        assert tok.decode(ids, group_tokens=False) == t, (t, tok.decode(ids, group_tokens=False))


def test_collator_and_model_forward():
    for attention_mask in (True, False):  # True = seperti XLS-R, False = seperti wav2vec2-base
        with tempfile.TemporaryDirectory() as d:
            ckpt = _tiny_checkpoint(d, attention_mask)
            proc = model.build_processor(paths, ckpt)
            cfg = ExperimentConfig(exp_id="test", checkpoint=ckpt)
            m = model.build_model(cfg, proc)
        feats = _features(proc)
        batch = model.DataCollatorCTCWithPadding(proc)(feats)

        assert ("attention_mask" in batch) == attention_mask
        lens = [len(f["labels"]) for f in feats]
        assert batch["labels"].shape == (3, max(lens))
        for row, n in zip(batch["labels"], lens):
            assert (row[n:] == -100).all() and (row[:n] >= 0).all()

        assert m.config.vocab_size == len(proc.tokenizer) and m.config.pad_token_id == 0
        assert not any(p.requires_grad for p in m.wav2vec2.feature_extractor.parameters())
        out = m(**batch)
        assert torch.isfinite(out.loss), out.loss
        assert out.logits.shape[-1] == len(proc.tokenizer)
        out.loss.backward()
        assert m.lm_head.weight.grad is not None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
