"""Self-check penyamaan ejaan K3 -> K7 (spelling.py) dan pemakaiannya di training. Tanpa GPU.

Jalankan dari root repo:  python tests/test_spelling.py
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data, spelling, train  # noqa: E402
from structs import ExperimentConfig, Paths, Prediction  # noqa: E402


def test_saved_map_is_safe():
    """Kamus arsip (dibangun dari korpus lama): kata dialek dan kandidat yang ditolak tidak ikut."""
    m = spelling.load_map(ROOT / spelling.MAP_FILE)
    assert m["opo"] == "apa" and m["iso"] == "isa" and m["dewe"] == "dhewe" and m["kui"] == "kuwi"
    for dialect in ("onok", "iku", "gak", "ambek", "arek", "tok", "koe", "enom"):
        assert dialect not in m, dialect


def test_harmonize():
    m = {"opo": "apa", "ngonokan": "ngono kan"}
    assert spelling.harmonize("opo iku ngonokan", m) == "apa iku ngono kan"
    assert spelling.harmonize("", m) == ""
    p = spelling.harmonize_predictions([Prediction("u", "Opo, iku?", "OPO iku")], m)[0]
    assert (p.reference, p.hypothesis) == ("apa iku", "apa iku")


def test_load_map_rejects_chains():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.csv"
        pd.DataFrame({"k3": ["a", "b"], "k7": ["b", "c"], "dipakai": [True, True]}).to_csv(f, index=False)
        try:
            spelling.load_map(f)
            assert False, "rantai a->b->c harus ditolak"
        except AssertionError as e:
            assert "kunci" in str(e)


def test_prepare_dataset_labels_use_k7_spelling():
    import model
    from test_audio_model import _tiny_checkpoint

    paths = Paths.from_root(ROOT)
    df = data.load_manifest(paths, "train").head(1).assign(text_norm="opo iku")
    with tempfile.TemporaryDirectory() as d:
        proc = model.build_processor(paths, _tiny_checkpoint(d, True))
    cfg = ExperimentConfig(exp_id="t")
    labels = lambda *m: proc.decode(train.prepare_dataset(df, paths, proc, cfg, *m)[0]["labels"], group_tokens=False)
    assert labels() == "opo iku"
    assert labels({"opo": "apa"}) == "apa iku"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
