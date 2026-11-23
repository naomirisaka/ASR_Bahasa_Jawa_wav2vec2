"""Self-check decoding LM (lm.py), jalur decoder di infer.py, dan speed perturbation (train.SpeedPerturb). Tanpa GPU.

Jalankan dari root repo:  python tests/test_lm.py
Tes decoder dilewati bila pyctcdecode belum terpasang (pip install --no-deps pyctcdecode==0.5.0 pygtrie).
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lm, train  # noqa: E402
from structs import Paths  # noqa: E402

ARPA = """\\data\\
ngram 1=3
ngram 2=1

\\1-grams:
-1.0\t<unk>\t0
-99\t<s>\t-0.3
-0.5\taku\t-0.2

\\2-grams:
-0.4\t<s> aku

\\end\\
"""


def test_write_lm_text_uses_train_only_and_cleans_extra():
    paths = Paths.from_root(ROOT)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "lm.txt"
        n = lm.write_lm_text(paths, out, extra_lines=["Aku 2 é-ÉMPAT!", "   ", "ê ü"])
        lines = out.read_text(encoding="utf-8").splitlines()
    train_lines = [t for t in lm.data.load_manifest(paths, "train").text_norm.dropna() if t]
    assert lines[:len(train_lines)] == train_lines and n == len(lines)
    assert lines[len(train_lines):] == ["aku loro e empat", "e u"]  # angka -> kata Jawa (text.normalize), lines[len(train_lines):]


def test_add_end_token():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "lm.arpa"
        f.write_text(ARPA, encoding="utf-8")
        assert lm.add_end_token(f)
        s = f.read_text(encoding="utf-8")
        assert "ngram 1=4" in s and "-99\t</s>\t-0.3" in s
        assert not lm.add_end_token(f)  # kedua kali tidak diubah lagi


def _peaked(text, vocab, n_vocab):
    """Log-prob tajam yang mengeja ``text`` (blank di antara karakter)."""
    ids = []
    for ch in text.replace(" ", "|"):
        ids += [vocab[ch], 0]
    lp = np.full((len(ids), n_vocab), -20.0, dtype=np.float32)
    lp[np.arange(len(ids)), ids] = 0.0
    return lp


def test_decoder_labels_match_tokenizer():
    try:
        import pyctcdecode  # noqa: F401
    except ImportError:
        print("SKIP test_decoder_labels_match_tokenizer: pyctcdecode belum terpasang")
        return
    import model

    proc = model.build_processor(Paths.from_root(ROOT), str(_tiny_ckpt()))
    dec = lm.build_decoder(proc)
    vocab = proc.tokenizer.get_vocab()
    lps = [_peaked("aku ra", vocab, len(vocab)), _peaked("kuwi", vocab, len(vocab))]
    assert lm.decode_all(dec, lps, beam_width=8) == ["aku ra", "kuwi"]
    greedy = [proc.batch_decode([lp.argmax(-1).tolist()])[0] for lp in lps]
    assert greedy == ["aku ra", "kuwi"]


def test_tune_scores_every_pair():
    try:
        import pyctcdecode  # noqa: F401
    except ImportError:
        print("SKIP test_tune_scores_every_pair: pyctcdecode belum terpasang")
        return
    import model
    import pandas as pd

    proc = model.build_processor(Paths.from_root(ROOT), str(_tiny_ckpt()))
    vocab = proc.tokenizer.get_vocab()
    lps = [_peaked("aku ra", vocab, len(vocab)), _peaked("kuwi", vocab, len(vocab))]
    df = pd.DataFrame({"utt_id": ["u0", "u1"], "text": ["Aku ra", "kuwi lho"]})
    t = lm.tune(lm.build_decoder(proc), lps, df, alphas=(0.5, 1.0), betas=(0.0,), beam_width=8)
    assert len(t) == 2 and list(t.columns) == ["alpha", "beta", "wer", "cer"]
    assert abs(t.wer[0] - 1 / 4) < 1e-9  # 1 kata hilang ("lho") dari 4 kata referensi


def test_infer_decoder_path():
    try:
        import pyctcdecode  # noqa: F401
    except ImportError:
        print("SKIP test_infer_decoder_path: pyctcdecode belum terpasang")
        return
    import importlib.util
    import types

    import infer
    if importlib.util.find_spec("gradio") is None:  # test_infer mengimpor demo (gradio); tidak dipakai di tes ini
        sys.modules["gradio"] = types.ModuleType("gradio")
    from test_infer import _setup

    with tempfile.TemporaryDirectory() as d:
        paths, df, best = _setup(d)
        net, proc = infer.load_trained(best, device="cpu")
        lps = infer.predict_log_probs(df, paths, net, proc, batch_size=2)
        assert len(lps) == len(df) and all(lp.shape[1] == len(proc.tokenizer) for lp in lps)
        assert all(np.allclose(np.exp(lp).sum(-1), 1, atol=1e-4) for lp in lps)
        greedy = [p.hypothesis for p in infer.predict_manifest(df, paths, net, proc, batch_size=2)]
        assert greedy == [proc.batch_decode([lp.argmax(-1).tolist()])[0].strip() for lp in lps]
        beam = infer.predict_manifest(df, paths, net, proc, batch_size=2, decoder=lm.build_decoder(proc))
        assert [p.utt_id for p in beam] == list(df.utt_id) and all(isinstance(p.hypothesis, str) for p in beam)


def test_speed_perturb():
    x = np.random.default_rng(0).standard_normal(16_000).astype(np.float32)
    ds = [{"input_values": x, "labels": [3, 4, 5]}]
    for rate, n in ((0.9, 17_778), (1.1, 14_545), (1.0, 16_000)):
        item = train.SpeedPerturb(ds, [rate])[0]
        assert abs(len(item["input_values"]) - n) <= 2, (rate, len(item["input_values"]))
        assert item["labels"] == [3, 4, 5]
    assert len(train.SpeedPerturb(ds, [0.9])) == 1


def _tiny_ckpt():
    from test_audio_model import _tiny_checkpoint

    d = Path(tempfile.mkdtemp())
    return _tiny_checkpoint(str(d), True)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
