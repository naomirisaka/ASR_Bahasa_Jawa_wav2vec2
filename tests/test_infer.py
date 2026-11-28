import contextlib
import io
import sys
import tempfile
from pathlib import Path
from unittest import mock
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import demo, infer, model, text  # noqa: E402
from structs import ExperimentConfig, Paths, Prediction, Utterance  # noqa: E402

TEXTS = ["amarga saka kebanjiran", "iki cukup parah", "aku lagi neng pasar", "mangan nasi goreng", "sesuk ujian"]

def _tiny_checkpoint(dirname: str, attention_mask: bool) -> str:
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(16,) * 7, feat_extract_norm="layer" if attention_mask else "group",
                         do_stable_layer_norm=attention_mask, num_conv_pos_embeddings=16)
    Wav2Vec2Model(cfg).save_pretrained(dirname)
    Wav2Vec2FeatureExtractor(return_attention_mask=attention_mask).save_pretrained(dirname)
    return dirname

def _setup(tmp: str, attention_mask: bool = True):
    torch.manual_seed(0)
    tmp = Path(tmp)
    paths = Paths.from_root(tmp, corpus=tmp / "corpus")
    (paths.corpus_data / "audio").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name, sr in (("a.wav", 16_000), ("b.wav", 48_000)):  # b.wav sengaja bukan 16 kHz
        sf.write(paths.corpus_data / "audio" / name, (0.1 * rng.standard_normal(sr * 10)).astype(np.float32), sr)
    text.save_vocab(text.build_vocab(TEXTS), paths.vocab_json)

    rows = []
    for i, t in enumerate(TEXTS):
        file, sr = ("a.wav", 16_000) if i < 3 else ("b.wav", 48_000)
        start = float(i)
        rows.append(dict(utt_id=f"u{i}", path=f"audio/{file}", start=start, end=start + 0.5 + 0.7 * i,
                         duration=0.5 + 0.7 * i, text=t.upper(), text_norm=t, speaker_id="K7_S01", kelompok="K7",
                         split="test", gender="F", dialek="x", topic_id="T01", environment="Indoor",
                         quality="Good", events="none", sample_rate=sr))
    df = pd.DataFrame(rows, columns=Utterance.columns())

    ckpt = _tiny_checkpoint(str(tmp / "ckpt"), attention_mask)
    proc = model.build_processor(paths, ckpt)
    net = model.build_model(ExperimentConfig(exp_id="t", checkpoint=ckpt), proc)
    best = tmp / "best"
    net.save_pretrained(best)
    proc.save_pretrained(best)
    return paths, df, best

def test_load_trained_returns_model_then_processor_in_eval_mode():
    with tempfile.TemporaryDirectory() as d:
        _, _, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        assert not net.training
        assert net.config.vocab_size == len(proc.tokenizer)

def test_transcribe_accepts_any_sample_rate_dtype_and_channels():
    with tempfile.TemporaryDirectory() as d:
        _, _, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        rng = np.random.default_rng(1)
        float_44k = (0.1 * rng.standard_normal(44_100)).astype(np.float32)
        int16_48k_stereo = (3000 * rng.standard_normal((48_000, 2))).astype(np.int16)
        float64_16k = 0.1 * rng.standard_normal(16_000)
        for wav, sr in ((float_44k, 44_100), (int16_48k_stereo, 48_000), (float64_16k, 16_000)):
            assert isinstance(infer.transcribe(wav, sr, net, proc), str)

def test_transcribe_empty_and_very_short_audio():
    with tempfile.TemporaryDirectory() as d:
        _, _, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        assert infer.transcribe(np.zeros(0, dtype=np.float32), 16_000, net, proc) == ""
        assert isinstance(infer.transcribe(np.zeros(100, dtype=np.float32), 16_000, net, proc), str)

def test_predict_manifest_contract():
    with tempfile.TemporaryDirectory() as d:
        paths, df, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        preds = infer.predict_manifest(df, paths, net, proc, batch_size=2)
        assert len(preds) == len(df) and all(isinstance(p, Prediction) for p in preds)
        assert [p.utt_id for p in preds] == list(df.utt_id)
        assert [p.reference for p in preds] == list(df.text)
        assert all(isinstance(p.hypothesis, str) for p in preds)
        assert infer.predict_manifest(df.iloc[0:0], paths, net, proc) == []

def test_predict_manifest_independent_of_batch_size_with_attention_mask():
    with tempfile.TemporaryDirectory() as d:
        paths, df, best = _setup(d, attention_mask=True)
        net, proc = infer.load_trained(best, device="cpu")
        one = [p.hypothesis for p in infer.predict_manifest(df, paths, net, proc, batch_size=1)]
        many = [p.hypothesis for p in infer.predict_manifest(df, paths, net, proc, batch_size=5)]
        assert one == many

def test_predict_matches_transcribe_on_same_segment():
    from audio import load_segment

    with tempfile.TemporaryDirectory() as d:
        paths, df, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        utt = Utterance.from_row(df.iloc[3])  # segmen dari file 48 kHz
        wav = load_segment(utt, paths)
        assert infer.transcribe(wav, 16_000, net, proc) == infer.predict_manifest(df.iloc[[3]], paths, net, proc)[0].hypothesis

def _run_with_inputs(fn, inputs):
    out = io.StringIO()
    with mock.patch("builtins.input", side_effect=inputs), contextlib.redirect_stdout(out):
        fn()
    return out.getvalue()

def test_demo_file_mode_transcribes_path_and_survives_bad_input():
    with tempfile.TemporaryDirectory() as d:
        paths, _, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        wav = str(paths.corpus_data / "audio" / "b.wav")  # 48 kHz
        bad = Path(d) / "bukan_audio.wav"
        bad.write_text("bukan audio")
        out = _run_with_inputs(lambda: demo.file_mode(net, proc),
                               [f'"{wav}"', str(Path(d) / "tidak_ada.wav"), str(bad), "q"])
        assert out.count("Transkripsi:") == 1
        assert "File tidak ditemukan" in out and "Gagal membaca" in out

def test_demo_menu_and_mic_mode():
    with tempfile.TemporaryDirectory() as d:
        paths, _, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        wav = str(paths.corpus_data / "audio" / "a.wav")
        out = _run_with_inputs(lambda: demo.interactive(net, proc), ["x", "2", wav, "", "q"])
        assert "Pilihan tidak dikenal" in out and out.count("Transkripsi:") == 1
        rec = np.random.RandomState(0).randn(demo.MIC_SR).astype("float32") * 0.1
        short = np.zeros(100, dtype="float32")
        with mock.patch.object(demo, "record_mic", side_effect=[short, rec]):
            out = _run_with_inputs(lambda: demo.interactive(net, proc), ["1", "", "", "q", "q"])
        assert "terlalu pendek" in out and out.count("Transkripsi:") == 1

def test_demo_uses_decoder_when_given_and_falls_back_without_lm():
    with tempfile.TemporaryDirectory() as d:
        paths, _, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        assert demo.load_decoder(proc, None) is None
        assert demo.load_decoder(proc, Path(d) / "tidak_ada.arpa") is None
        fake = mock.Mock(decode=mock.Mock(return_value="hasil decoder"))
        wav = str(paths.corpus_data / "audio" / "a.wav")
        out = _run_with_inputs(lambda: demo.file_mode(net, proc, fake), [wav, "q"])
        assert "Transkripsi: hasil decoder" in out and fake.decode.called

def test_demo_load_model_missing_folder_and_spinner():
    try:
        demo.load_model(Path(tempfile.gettempdir()) / "tidak_ada_model")
        assert False, "harus error"
    except FileNotFoundError as e:
        assert "Folder model tidak ditemukan" in str(e)
    with tempfile.TemporaryDirectory() as d:
        _, _, best = _setup(d)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            net, proc = demo.load_model(best)
        assert "Memuat model" in out.getvalue() and not net.training

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)