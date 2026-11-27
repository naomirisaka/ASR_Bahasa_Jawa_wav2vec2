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

import torch  # noqa: E402
from transformers import Wav2Vec2Processor  # noqa: E402

import spelling  # noqa: E402
import train  # noqa: E402
from structs import ExperimentConfig, Paths  # noqa: E402
from test_audio_model import _tiny_checkpoint  # noqa: E402


def test_train_and_resume():
    paths = Paths.from_root(ROOT)
    with tempfile.TemporaryDirectory() as d:
        cfg = ExperimentConfig(exp_id="_smoke_test", checkpoint=_tiny_checkpoint(d, True), num_train_epochs=2,
                               per_device_train_batch_size=2, gradient_accumulation_steps=1, fp16=False,
                               eval_steps=4, save_total_limit=2, extra={"limit": 12, "freeze_transformer_steps": 2,
                                                       "speed_perturb": [0.9, 1.0, 1.1],
                                                       "spelling_map": spelling.MAP_FILE})
        run = paths.run_dir(cfg.exp_id)
        shutil.rmtree(run, ignore_errors=True)
        try:
            best = train.train(cfg, paths)
            reloaded = Wav2Vec2Processor.from_pretrained(best)  # yang dilakukan infer.load_trained
            assert len(reloaded.tokenizer) == 29 and reloaded.feature_extractor.return_attention_mask
            assert (best / "config.json").exists()
            out = json.loads((run / "log_history.json").read_text())
            log = out["log_history"]
            assert any("eval_wer" in x for x in log), "validation WER tidak tercatat"
            steps_1 = max(x["step"] for x in log)
            assert [(s["start_step"], s["end_step"]) for s in out["sessions"]] == [(0, steps_1)], out["sessions"]
            total_1 = out["train_seconds_total"]
            assert total_1 == out["sessions"][0]["seconds"] >= 0
            ckpt = train.last_complete_checkpoint(run / "checkpoints")
            assert (Path(ckpt) / train.TIME_FILE).exists(), "riwayat waktu tidak ikut tersimpan di checkpoint"

            # model di best/ bisa dimuat ulang dan memberi WER validation yang sama dengan yang terbaik di log
            ev = train.evaluate_checkpoint(best, paths, batch_size=2, limit=12,
                                           spelling_map=spelling.load_map(ROOT / spelling.MAP_FILE))
            best_wer = min(x["eval_wer"] for x in log if "eval_wer" in x)
            assert abs(ev["eval_wer"] - best_wer) < 1e-6, (ev["eval_wer"], best_wer)
            assert ev["n_segments"] == 12

            # runtime "putus", lalu dijalankan lagi dengan epoch lebih banyak: harus lanjut, bukan mulai dari nol
            train.train(replace(cfg, num_train_epochs=3), paths)
            out = json.loads((run / "log_history.json").read_text())
            steps_2 = max(x["step"] for x in out["log_history"])
            assert steps_2 > steps_1, (steps_1, steps_2)

            # waktu sesi pertama tidak hilang setelah resume
            sessions = out["sessions"]
            assert [(s["start_step"], s["end_step"]) for s in sessions] == [(0, steps_1), (steps_1, steps_2)], sessions
            assert sessions[0]["seconds"] == total_1
            assert out["train_seconds_total"] == sum(s["seconds"] for s in sessions) >= total_1

            # info GPU tercatat per sesi; di CPU nilainya None (jalur GPU diuji di test_gpu_fields_on_cuda)
            if not torch.cuda.is_available():
                for s in sessions:
                    assert (s["gpu"], s["vram_total_gb"], s["vram_peak_gb"]) == (None, None, None), s
            print("steps:", steps_1, "->", steps_2, "| sesi:", sessions)
        finally:
            shutil.rmtree(run, ignore_errors=True)


def test_raw_text_training():
    """raw_text: vocabulary dan label dari transkrip asli (huruf besar, tanda baca), bolak-balik tanpa berubah."""
    paths = Paths.from_root(ROOT)
    with tempfile.TemporaryDirectory() as d:
        cfg = ExperimentConfig(exp_id="_smoke_raw", checkpoint=_tiny_checkpoint(d, True), num_train_epochs=1,
                               per_device_train_batch_size=2, gradient_accumulation_steps=1, fp16=False,
                               eval_steps=3, extra={"limit": 6, "raw_text": True})
        run = paths.run_dir(cfg.exp_id)
        shutil.rmtree(run, ignore_errors=True)
        try:
            proc = Wav2Vec2Processor.from_pretrained(train.train(cfg, paths))
            texts = train.raw_labels(train.data.load_manifest(paths, "train")).text_norm
            assert len(proc.tokenizer) > 29 and {"A", ",", "[", "q"} <= set(proc.tokenizer.get_vocab())
            for t in texts:
                got = proc.decode(proc.tokenizer(t).input_ids, group_tokens=False)
                assert got == t, (t, got)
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


def test_previous_sessions_from_old_checkpoint():
    """Checkpoint dari kode lama (tanpa train_time.json): waktunya tidak diketahui, bukan dianggap 0."""
    with tempfile.TemporaryDirectory() as d:
        assert train.previous_sessions(None) == []
        old = Path(d) / "checkpoint-400"
        old.mkdir()
        sessions = train.previous_sessions(str(old))
        assert sessions == [{"start_step": 0, "end_step": 400, "seconds": None}]
        assert train.total_seconds(sessions) is None
        assert train.total_seconds(sessions + [{"start_step": 400, "end_step": 600, "seconds": 30}]) is None
        assert train.total_seconds([{"start_step": 0, "end_step": 200, "seconds": 20},
                                    {"start_step": 200, "end_step": 400, "seconds": 25}]) == 45


def test_gpu_fields_on_cuda():
    """Jalur GPU dengan torch.cuda tiruan (laptop tanpa CUDA): nama GPU, VRAM total, dan VRAM puncak masuk ke sesi
    dan ke train_time.json di checkpoint."""
    from types import SimpleNamespace
    from unittest import mock

    fake = {
        "is_available": lambda: True,
        "current_device": lambda: 0,
        "get_device_name": lambda dev: "Fake GPU",
        "get_device_properties": lambda dev: SimpleNamespace(total_memory=16 * 2**30),
        "reset_peak_memory_stats": lambda *a: None,
        "max_memory_reserved": lambda *a: int(12.5 * 2**30),
    }
    with tempfile.TemporaryDirectory() as d, mock.patch.multiple(torch.cuda, **fake):
        cb = train.train_time_callback(200, [{"start_step": 0, "end_step": 200, "seconds": 60}])
        cb.on_train_begin(None, SimpleNamespace(global_step=200), None)
        (Path(d) / "checkpoint-400").mkdir()
        cb.on_save(SimpleNamespace(output_dir=d), SimpleNamespace(global_step=400), None)
        saved = json.loads((Path(d) / "checkpoint-400" / train.TIME_FILE).read_text())
    assert saved[0] == {"start_step": 0, "end_step": 200, "seconds": 60}  # sesi lama tidak diubah
    new = saved[1]
    assert (new["start_step"], new["end_step"]) == (200, 400)
    assert (new["gpu"], new["vram_total_gb"], new["vram_peak_gb"]) == ("Fake GPU", 16.0, 12.5), new


def test_summarize_runs_on_saved_logs():
    """Ringkasan dari log run yang tersimpan di results/runs: urut WER, run lama tanpa waktu."""
    df = train.summarize_runs(ROOT / "results" / "runs")
    assert df.wer.is_monotonic_increasing and df.exp_id.is_unique
    runs = df.set_index("exp_id")
    e60 = runs.loc["xlsr300m_e60"]
    assert round(e60.wer, 4) == 0.4853 and e60.epoch == 60, e60
    assert e60.menit == 85 and e60.gpu == "NVIDIA A100-SXM4-40GB", e60
    old = runs.loc["xlsr300m_baseline"]
    assert old.menit is None or old.menit != old.menit, old  # run lama: waktu total tidak tercatat (None/NaN)


def test_val_labels_use_official_reference():
    """Label validation memakai referensi resmi (disfluency tetap ada), berbeda dengan label training."""
    df = train.data.load_manifest(Paths.from_root(ROOT), "val")
    out = train.official_labels(df)
    assert (out.text_norm == df.text.map(train.normalize)).all()
    assert (out.text_norm != df.text_norm).any()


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
    test_previous_sessions_from_old_checkpoint()
    print("OK test_previous_sessions_from_old_checkpoint")
    test_gpu_fields_on_cuda()
    print("OK test_gpu_fields_on_cuda")
    test_summarize_runs_on_saved_logs()
    print("OK test_summarize_runs_on_saved_logs")
    test_val_labels_use_official_reference()
    print("OK test_val_labels_use_official_reference")
    test_freeze_encoder_callback()
    print("OK test_freeze_encoder_callback")
    test_train_and_resume()
    print("OK test_train_and_resume")
    test_raw_text_training()
    print("OK test_raw_text_training")
