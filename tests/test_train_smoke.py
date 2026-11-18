"""Smoke test train.train di CPU dengan wav2vec2 mini: training jalan, model terbaik tersimpan, dan resume bekerja.

Jalankan dari root repo:  python tests/test_train_smoke.py
"""
import json
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import Wav2Vec2Processor  # noqa: E402

import train  # noqa: E402
from structs import ExperimentConfig, Paths  # noqa: E402
from test_audio_model import _tiny_checkpoint  # noqa: E402


def test_train_and_resume():
    paths = Paths.from_root(ROOT)
    with tempfile.TemporaryDirectory() as d:
        cfg = ExperimentConfig(exp_id="_smoke_test", checkpoint=_tiny_checkpoint(d, True), num_train_epochs=2,
                               per_device_train_batch_size=2, gradient_accumulation_steps=1, fp16=False,
                               eval_steps=4, save_total_limit=2, extra={"limit": 12, "freeze_transformer_steps": 2})
        run = paths.run_dir(cfg.exp_id)
        shutil.rmtree(run, ignore_errors=True)
        try:
            best = train.train(cfg, paths)
            reloaded = Wav2Vec2Processor.from_pretrained(best)  # yang dilakukan infer.load_trained
            assert len(reloaded.tokenizer) == 29 and reloaded.feature_extractor.return_attention_mask
            assert (best / "config.json").exists()
            log = json.loads((run / "log_history.json").read_text())["log_history"]
            assert any("eval_wer" in x for x in log), "validation WER tidak tercatat"
            steps_1 = max(x["step"] for x in log)

            # runtime "putus", lalu dijalankan lagi dengan epoch lebih banyak: harus lanjut, bukan mulai dari nol
            train.train(replace(cfg, num_train_epochs=3), paths)
            log = json.loads((run / "log_history.json").read_text())["log_history"]
            steps_2 = max(x["step"] for x in log)
            assert steps_2 > steps_1, (steps_1, steps_2)
            print("steps:", steps_1, "->", steps_2)
        finally:
            shutil.rmtree(run, ignore_errors=True)


def test_last_complete_checkpoint_skips_partial():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        assert train.last_complete_checkpoint(d / "belum_ada") is None
        for name, complete in (("checkpoint-2", True), ("checkpoint-10", True), ("checkpoint-12", False)):
            (d / name).mkdir()
            if complete:
                (d / name / "trainer_state.json").write_text("{}")
        assert Path(train.last_complete_checkpoint(d)).name == "checkpoint-10"  # 10 > 2 secara numerik, 12 setengah jalan


def test_freeze_encoder_callback():
    from types import SimpleNamespace

    import model
    with tempfile.TemporaryDirectory() as d:
        ckpt = _tiny_checkpoint(d, False)
        net = model.build_model(ExperimentConfig(exp_id="t", checkpoint=ckpt), model.build_processor(Paths.from_root(ROOT), ckpt))
    cb = train.freeze_encoder_callback(net, 3)
    enc = lambda: {p.requires_grad for p in net.wav2vec2.encoder.parameters()}
    cb.on_train_begin(None, SimpleNamespace(global_step=0), None)
    assert enc() == {False} and net.lm_head.weight.requires_grad
    cb.on_step_end(None, SimpleNamespace(global_step=2), None)
    assert enc() == {False}
    cb.on_step_end(None, SimpleNamespace(global_step=3), None)
    assert enc() == {True}
    assert not any(p.requires_grad for p in net.wav2vec2.feature_extractor.parameters())  # CNN tetap beku
    cb.on_train_begin(None, SimpleNamespace(global_step=5), None)  # resume setelah masa beku
    assert enc() == {True}


if __name__ == "__main__":
    test_last_complete_checkpoint_skips_partial()
    print("OK test_last_complete_checkpoint_skips_partial")
    test_freeze_encoder_callback()
    print("OK test_freeze_encoder_callback")
    test_train_and_resume()
    print("OK test_train_and_resume")
