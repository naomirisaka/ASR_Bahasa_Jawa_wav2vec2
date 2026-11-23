"""Self-check penyamaan ejaan K3 -> K7 (spelling.py) dan pemakaiannya di training. Tanpa GPU.

Jalankan dari root repo:  python tests/test_spelling.py
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import spelling, train  # noqa: E402
from structs import ExperimentConfig, Paths, Prediction  # noqa: E402


def test_saved_map_is_current_and_safe():
    """CSV yang di-commit sama dengan hasil build_map; kata dialek dan kandidat yang ditolak tidak ikut."""
    paths = Paths.from_root(ROOT)
    saved = pd.read_csv(ROOT / spelling.MAP_FILE).fillna({"alasan_ditolak": ""})  # sel kosong terbaca NaN
    built = spelling.build_map(paths)
    pd.testing.assert_frame_equal(saved, built, check_dtype=False)
    m = spelling.load_map(ROOT / spelling.MAP_FILE)
    assert m["opo"] == "apa" and m["iso"] == "isa" and m["dewe"] == "dhewe" and m["kui"] == "kuwi"
    for dialect in ("onok", "iku", "gak", "ambek", "arek", "tok", "koe", "enom"):
        assert dialect not in m, dialect


def test_map_built_without_test_split():
    """Kata yang hanya ada di test tidak boleh masuk kamus (kamus dibangun dari train + val)."""
    paths = Paths.from_root(ROOT)
    words = lambda s: {w for t in spelling.data.load_manifest(paths, s).text_norm.dropna() for w in t.split()}
    only_test = words("test") - words("train") - words("val")
    assert not (only_test & set(spelling.build_map(paths).k3))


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
    df = spelling.data.load_manifest(paths, "train")
    df = df[(df.kelompok == "K3") & df.text_norm.str.contains(r"\bopo\b")].head(1)
    with tempfile.TemporaryDirectory() as d:
        proc = model.build_processor(paths, _tiny_checkpoint(d, True))
    m = spelling.load_map(ROOT / spelling.MAP_FILE)
    cfg = ExperimentConfig(exp_id="t")
    plain = train.prepare_dataset(df, paths, proc, cfg)[0]["labels"]
    k7 = train.prepare_dataset(df, paths, proc, cfg, m)[0]["labels"]
    assert proc.decode(plain, group_tokens=False) == df.text_norm.iloc[0]
    assert proc.decode(k7, group_tokens=False) == spelling.harmonize(df.text_norm.iloc[0], m)
    assert " apa " in f" {proc.decode(k7, group_tokens=False)} "


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK", name)
