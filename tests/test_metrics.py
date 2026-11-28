"""Self-check fungsi evaluasi tambahan (metrics.py). Tanpa GPU:  python tests/test_metrics.py"""
import sys
import tempfile
from pathlib import Path

import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data, metrics  # noqa: E402
from structs import TARGET_SR, Paths  # noqa: E402

PATHS = Paths.from_root(ROOT)


def test_load_predictions():
    df = data.load_manifest(PATHS, "test").head(3)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.csv"
        pd.DataFrame({"exp_id": "a", "utt_id": df.utt_id[::-1], "hypothesis": ["", "x", "y"]}).to_csv(f, index=False)
        preds = metrics.load_predictions(f, df)["a"]
        assert {p.utt_id: p.reference for p in preds} == dict(zip(df.utt_id, df.text))
        assert preds[0].hypothesis == "" and metrics.corpus_scores(preds).wer > 0
        pd.DataFrame({"exp_id": "a", "utt_id": df.utt_id[:2], "hypothesis": ["x", "y"]}).to_csv(f, index=False)
        try:
            metrics.load_predictions(f, df)
            assert False, "segmen tidak lengkap harus ditolak"
        except AssertionError as e:
            assert "tidak sama" in str(e)


def test_plot_learning_curves():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "lc.png"
        fig = metrics.plot_learning_curves(ROOT / "results" / "runs", {"1B": ["xlsr1b_lr1e4_v2"]}, "xlsr1b_lr1e4_v2", out)
        assert out.stat().st_size > 1000 and len(fig.axes) == 2 and len(fig.axes[1].lines) == 2


def test_export_example_audio():
    df = data.load_manifest(PATHS, "test")
    examples = df.head(2).assign(category=["Accurate", "Difficult"])
    with tempfile.TemporaryDirectory() as d:
        out = metrics.export_example_audio(examples, df, PATHS, Path(d))
        for row, dur in zip(out.itertuples(), df.duration):
            wav, sr = sf.read(Path(d) / row.file)
            assert sr == TARGET_SR and abs(len(wav) / sr - dur) < 0.01


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
