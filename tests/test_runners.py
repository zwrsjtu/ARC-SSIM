"""Exercise the Bash runners with temporary files and stand-in GPU commands."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FACTORIAL = "stage3/scripts/run_factorial_one.sh"
LONG = "final_extension/scripts/run_long_one.sh"
EVALUATE = "final_extension/scripts/evaluate_playroom_30k.sh"
TRAIN = [(FACTORIAL, "A", "A_run1", "_gpu_samples.csv", "_wall_time.txt"),
         (LONG, "baseline", "playroom_30k_baseline", "_gpu.csv", "_wall.txt")]


def write(path, text="sentinel"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def hashes(root):
    return {p: hashlib.sha256(p.read_bytes()).digest() for p in root.rglob("*") if p.is_file()}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.logs = self.root / "logs"
        self.models = self.root / "models"
        scene = self.root / "scene"
        write(scene / "sparse/0/cameras.bin")
        (scene / "images").mkdir()
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PLAYROOM_PATH=str(scene),
                        SCENE_PATH=str(scene), OUTPUT_ROOT=str(self.models), LOG_ROOT=str(self.logs),
                        LONG_OUTPUT_ROOT=str(self.models), LONG_LOG_ROOT=str(self.logs),
                        PATH=f"{self.root}:{os.environ['PATH']}", PYTHON=sys.executable,
                        TEST_DIR=str(self.root), TORCH_HOME=str(self.root / "weights"))
        # The sampler publishes its PID so each test can verify that the EXIT trap reaped it.
        write(self.root / "nvidia-smi", """#!/bin/bash
if [[ "$*" == *" -l 1"* ]]; then
  echo $$ > "$TEST_DIR/monitor"
  exec sleep 20
fi
# A snapshot failure must not mask a prior training failure.
if [[ -f "$TEST_DIR/failed" ]]; then exit 88; fi
echo snapshot
""")
        write(self.root / "python", """#!/bin/bash
set -eu
if [[ "$1" == "-" ]]; then exec "$PYTHON" "$@"; fi
script=$1
shift
step=${ITERATIONS:-7000}
if [[ "$EXPECT_MONITOR" == 1 ]]; then
  for i in {1..100}; do [[ -s "$TEST_DIR/monitor" ]] && break; sleep 0.01; done
fi
echo "$script" >> "$TEST_DIR/calls"
if [[ -n "${FAIL_AT:-}" && "$script" == */"$FAIL_AT" ]]; then
  touch "$TEST_DIR/failed"
  exit 37
fi
while (( $# )); do
  case "$1" in
    -m) model=$2 ;;
    --iteration) step=$2 ;;
  esac
  shift
done
case "$script" in
  */train.py)
    mkdir -p "$model"
    echo test > "$model/training_timing.csv"
    echo test > "$model/training_stage_timing.csv" ;;
  */render.py) mkdir -p "$model/test/ours_$step"/{renders,gt} ;;
  */metrics.py) echo test > "$model/results.json"; echo test > "$model/per_view.json" ;;
esac
""")
        for name in ("nvidia-smi", "python"):
            (self.root / name).chmod(0o755)

    def invoke(self, script, *args, code=0, **extra):
        target = self.root / "reproduction" / script
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "reproduction" / script, target)
        monitor = "1" if script in (FACTORIAL, LONG, EVALUATE) else "0"
        result = subprocess.run(["bash", target, *args], cwd=self.root, timeout=10,
                                env={**self.env, "EXPECT_MONITOR": monitor, **extra}, capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stderr

    def models_ready(self):
        for method in ("baseline", "arc", "combined"):
            model = self.models / method
            write(model / "cfg_args")
            for step in (7000, 15000, 30000):
                write(model / f"point_cloud/iteration_{step}/point_cloud.ply")

    def assert_reaped(self):
        pid = int((self.root / "monitor").read_text())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        (self.root / "monitor").unlink()

    def test_preserve_training_artifacts(self):
        for script, arg, prefix, gpu, wall in TRAIN:
            for suffix in (".log", gpu, wall, "_gpu_before.txt", "_gpu_after.txt"):
                with self.subTest(script=script, suffix=suffix):
                    existing = self.logs / (prefix + suffix)
                    write(existing)
                    before = hashes(self.logs)
                    self.assertIn(str(existing), self.invoke(script, arg, code=3))
                    self.assertEqual(before, hashes(self.logs))
                    existing.unlink()
            prior = self.models / ("A_run1" if script == FACTORIAL else arg) / "prior"
            write(prior)
            before = hashes(self.models)
            self.invoke(script, arg, code=3)
            self.assertEqual(before, hashes(self.models))
        self.assertFalse((self.root / "calls").exists())

    def test_training_success(self):
        for script, arg, prefix, _, wall in TRAIN:
            self.invoke(script, arg)
            self.assertIn("train_exit_code=0", (self.logs / (prefix + wall)).read_text())
            self.assert_reaped()

    def test_training_error_survives_snapshot_failure(self):
        for script, arg, prefix, _, wall in TRAIN:
            self.invoke(script, arg, code=37, FAIL_AT="train.py")
            self.assertIn("train_exit_code=37", (self.logs / (prefix + wall)).read_text())
            self.assert_reaped()
            (self.root / "failed").unlink()

    def test_evaluation_preserves_late_outputs(self):
        self.models_ready()
        model = self.models / "combined"
        cases = [(model / "results.json", 6), (model / "per_view.json", 6),
                 (model / "test/ours_30000", 3),
                 (self.logs / "render_playroom_30k_combined_30000.log", 4),
                 (self.logs / "metrics_playroom_30k_combined.log", 4)]
        cases.extend((self.logs / ("playroom_30k_evaluation_" + suffix), 4)
                     for suffix in ("gpu_before.txt", "gpu_after.txt", "gpu.csv", "wall.txt"))
        for existing, code in cases:
            with self.subTest(path=existing):
                write(existing)
                before = hashes(self.models), hashes(self.logs)
                self.assertIn(str(existing), self.invoke(EVALUATE, code=code))
                self.assertEqual(before, (hashes(self.models), hashes(self.logs)))
                existing.unlink()
        self.assertFalse((self.root / "calls").exists())

    def test_invalid_late_checkpoint_prevents_any_render(self):
        self.models_ready()
        ply = self.models / "combined/point_cloud/iteration_15000/point_cloud.ply"
        ply.unlink()
        for kind in ("missing", "empty", "directory"):
            with self.subTest(kind=kind):
                if kind == "empty":
                    ply.touch()
                if kind == "directory":
                    ply.unlink()
                    ply.mkdir()
                self.assertIn(str(ply), self.invoke(EVALUATE, code=2))
                self.assertFalse(self.logs.exists())
                self.assertFalse((self.root / "calls").exists())

    def test_evaluation_success(self):
        self.models_ready()
        self.invoke(EVALUATE)
        calls = (self.root / "calls").read_text().splitlines()
        self.assertEqual(calls.count(str(self.root / "render.py")), 9)
        self.assertEqual(calls.count(str(self.root / "metrics.py")), 3)
        self.assert_reaped()

    def test_evaluation_child_failures(self):
        for child in ("render.py", "metrics.py"):
            with self.subTest(child=child):
                self.models_ready()
                self.invoke(EVALUATE, code=37, FAIL_AT=child)
                self.assert_reaped()
                self.assertFalse((self.logs / "playroom_30k_evaluation_wall.txt").exists())
                (self.root / "failed").unlink()
                shutil.rmtree(self.logs)
                shutil.rmtree(self.models)

    def test_threshold_wrapper_reaches_first_benchmark(self):
        self.models_ready()
        out = self.root / "sweep"
        self.invoke("stage2/scripts/run_threshold_sweep_safe.sh", code=37,
                    MODEL_PATH=str(self.models / "baseline"), RUN_ROOT=str(out),
                    SCENE_NAME="playroom", FAIL_AT="fixed_backward_benchmark.py")
        status = out / "results/threshold_raw/playroom/baseline/threshold_na/rep_1/attempt_01/status.txt"
        self.assertIn("exit_status=37", status.read_text())

    def test_stage1_evaluation_resolves_moved_scripts(self):
        for method in ("baseline", "sw_b", "sw_s"):
            write(self.root / f"output/playroom/{method}/point_cloud/iteration_7000/point_cloud.ply")
        self.invoke("stage1/scripts/evaluate.sh", ITERATIONS="7000")
        calls = (self.root / "calls").read_text().splitlines()
        expected = ["render.py", "metrics.py"] * 3 + [
            "reproduction/stage1/scripts/collect_results.py", "reproduction/stage1/scripts/plot_results.py"]
        self.assertEqual(calls, [str(self.root / path) for path in expected])
        self.assertTrue(all((ROOT / path).is_file() for path in expected))
