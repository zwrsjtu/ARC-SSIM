"""Temporary synthetic 30k-shaped inputs. No GPU, training or archived results."""
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.summary.writer.record_writer import RecordWriter

from reproduction.final_extension.scripts import aggregate_long_training as agg


class TestAggregation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "baseline"
        self.out = self.root / "out"

    def fixture(self):
        m = self.model
        m.mkdir()
        (m / "cfg_args").write_text("Namespace(eval=True, resolution=-1)")
        (self.root / "playroom_30k_baseline_wall.txt").write_text(
            "e2e_training_wall_s=125\ntrain_exit_code=0\n")
        (self.root / "playroom_30k_baseline_gpu.csv").write_text(
            "2026/01/01 00:00:00.000, 50, 200, 1800, 9000, 5000, 12288, 90\n")
        (self.root / "playroom_30k_baseline.log").write_text(
            "Training progress: 100%| | 30000/30000 [02:00<00:00]\n")
        (m / "training_loop_summary.csv").write_text(
            "training_loop_wall_s,iterations,mean_cuda_event_iteration_ms,training_loop_start_epoch_s\n"
            "120,30000,1,1000\n")
        (m / "training_timing.csv").write_text(
            "iteration,cuda_event_render_loss_backward_ms\n" +
            "".join(f"{i},1\n" for i in range(1, 30001)))
        (m / "training_stage_timing.csv").write_text(
            "iteration_start,iteration_end,interval_wall_s,cumulative_training_loop_wall_s,"
            "cuda_event_render_loss_backward_mean_ms,cuda_event_render_loss_backward_sample_sd_ms,"
            "gaussian_count,training_loss_ema\n" +
            "".join(f"{i-4999},{i},20,{i//250},1,0,1,0.1\n" for i in range(5000, 30001, 5000)))
        scores, details = {}, {}
        for step in (7000, 15000, 30000):
            key = f"ours_{step}"
            ply = m / f"point_cloud/iteration_{step}/point_cloud.ply"
            ply.parent.mkdir(parents=True)
            ply.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n1\n")
            render = m / "test" / key / "renders/00000.png"
            render.parent.mkdir(parents=True)
            Image.new("RGB", (2, 2), "black").save(render)
            scores[key] = {"PSNR": math.inf if step == 7000 else 30., "SSIM": 0.9, "LPIPS": 0.1}
            details[key] = {metric: {render.name: val} for metric, val in scores[key].items()}
        (m / "results.json").write_text(json.dumps(scores))
        (m / "per_view.json").write_text(json.dumps(details))

    def write_events(self, last):
        with (self.model / "events.out.tfevents.fixture").open("wb") as f:
            writer = RecordWriter(f)
            for i in range(1, last + 1):
                event = Event(step=i, wall_time=1000 + i / 250)
                for tag in ("train_loss_patches/total_loss", "train_loss_patches/l1_loss", "iter_time"):
                    event.summary.value.add(tag=tag, simple_value=1.)
                if i in (7000, 15000, 30000):
                    for tag in ("total_points", "test/loss_viewpoint - psnr", "test/loss_viewpoint - l1_loss"):
                        event.summary.value.add(tag=tag, simple_value=1.)
                writer.write(event.SerializeToString())

    def run_cli(self, *options):
        return subprocess.run([sys.executable, agg.__file__, "--run-root", self.root,
                               "--log-root", self.root, "--out", self.out, *options],
                              capture_output=True, text=True)

    def reject(self, message):
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.out.exists())

    def test_missing_inputs_and_failed_run(self):
        self.reject("cfg_args")
        self.fixture()
        wall = self.root / "playroom_30k_baseline_wall.txt"
        original = wall.read_text()
        wall.write_text(original.replace("code=0", "code=9"))
        self.reject("train_exit_code")
        wall.write_text(original)
        (self.model / "per_view.json").unlink()
        self.reject("per_view.json")

    def test_timing_gaps_duplicates_invalid_latency_and_interval(self):
        self.fixture()
        path = self.model / "training_timing.csv"
        valid = path.read_text()
        for row, why in [("", "30000 timing rows"), ("9,1\n", "timing iteration 10"),
                         ("10,nan\n", "latency at iteration 10")]:
            with self.subTest(row=row):
                path.write_text(valid.replace("10,1\n", row, 1))
                self.reject(why)
        path.write_text(valid)
        stages = self.model / "training_stage_timing.csv"
        stages.write_text(stages.read_text().replace("5001,10000", "5000,10000"))
        self.reject("interval ending at 10000")

    def test_bad_checkpoint_and_per_view_metrics(self):
        self.fixture()
        for file, metric, value, why in [
            ("results.json", None, None, "Missing checkpoint ours_15000"),
            ("results.json", "PSNR", -math.inf, "Invalid PSNR"),
            ("results.json", "SSIM", math.inf, "Invalid SSIM"),
            ("per_view.json", "PSNR", {"other.png": 30.}, "Incomplete per-view PSNR"),
            ("per_view.json", "LPIPS", {"00000.png": math.nan}, "Invalid LPIPS"),
            ("per_view.json", "PSNR", {"00000.png": 20.}, "Inconsistent PSNR mean"),
        ]:
            with self.subTest(why=why):
                path = self.model / file
                original = path.read_text()
                data = json.loads(original)
                if metric is None:
                    del data["ours_15000"]
                else:
                    data["ours_15000"][metric] = value
                path.write_text(json.dumps(data))
                self.reject(why)
                path.write_text(original)

    def test_missing_and_partial_tensorboard(self):
        self.fixture()
        self.reject("Missing TensorBoard tag")
        self.write_events(7000)  # All tags are present, but later steps are missing.
        self.reject("Incomplete TensorBoard steps")

    def test_complete_inputs(self):
        self.fixture()
        self.write_events(30000)
        for method in ("arc", "combined"):
            shutil.copytree(self.model, self.root / method)
            for log in self.root.glob("playroom_30k_baseline*"):
                shutil.copyfile(log, log.with_name(log.name.replace("baseline", method)))
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        for file, count in {"long_training_runs": 3, "long_training_intervals": 18,
                            "long_training_quality": 9, "long_training_per_view_quality": 9,
                            "long_training_iteration_timing": 90000, "training_scalars": 270027,
                            "long_training_summary": 3, "time_to_quality": 9}.items():
            with (self.out / f"{file}.csv").open() as f:
                reader = csv.DictReader(f)
                # Compare only the column names, never the archived measurements.
                schema = Path(agg.__file__).resolve().parents[1] / "results" / f"{file}.csv"
                with schema.open() as reference:
                    self.assertEqual(reader.fieldnames, next(csv.reader(reference)), file)
                self.assertEqual(sum(1 for _ in reader), count, file)
        rows = agg.read_rows(self.out / "long_training_quality.csv")
        self.assertEqual(float(rows[0]["psnr"]), math.inf)
        self.assertEqual(rows[0]["cumulative_training_loop_time_s_tqdm"], "")
        self.assertEqual(float(rows[-1]["cumulative_training_loop_time_s_tqdm"]), 120.)
        self.assertEqual(len(list((self.out / "configs").glob("*_cfg_args.txt"))), 3)

        # Even --overwrite must finish checking the last method before writing.
        sentinel = self.out / "long_training_runs.csv"
        sentinel.write_text("keep this")
        (self.root / "combined" / "results.json").unlink()
        result = self.run_cli("--overwrite")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("combined/results.json", result.stderr)
        self.assertEqual(sentinel.read_text(), "keep this")
