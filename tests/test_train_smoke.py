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
                               eval_steps=4, save_total_limit=2, extra={"limit": 12})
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


if __name__ == "__main__":
    test_train_and_resume()
    print("OK test_train_and_resume")
