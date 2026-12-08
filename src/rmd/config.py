"""Every fixed choice of the experiment in one place, so the scripts and the README read the same values."""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
WORK = ROOT / "work"  # large regenerable files: embeddings, teacher scores, trained models

STUDENT = "BAAI/bge-small-en-v1.5"
SEED = 42
DEV_QUERIES = 100  # held out of BEIR's SciFact train split; used to pick the teacher and settings, never to train

CANDIDATES_PER_SOURCE = 10  # student top-10 plus BM25 top-10 per training query, merged
LIST_SIZE = 8  # teacher's top candidate plus 7 others per training list
LISTS_PER_QUERY = 2  # two lists per query, each with its own draw of negatives
RERANK_DEPTH = 100

# Training. Cosine scores live in [-1, 1], so the student needs a small temperature to express a sharp ranking.
STUDENT_TEMPERATURE = 0.05
TEACHER_TEMPERATURE = 1.0
EPOCHS = 1
BATCH_SIZE = 32
LEARNING_RATE = 3e-5


def run_name(fraction: float, epochs: int = EPOCHS) -> str:
    """student-f100 for the main setting; a different epoch count adds a suffix, as in student-f100-e2."""
    suffix = "" if epochs == EPOCHS else f"-e{epochs}"
    return f"student-f{int(fraction * 100):03d}{suffix}"


VARIANT_EPOCHS = 2  # the one variation tried: two epochs instead of one on all training queries


def trained_runs() -> list[tuple[str, int]]:
    """Full-data runs that have been evaluated: the main setting and the variation."""
    return [
        (run_name(1.0, e), e) for e in (EPOCHS, VARIANT_EPOCHS) if (RESULTS / f"after_{run_name(1.0, e)}.json").exists()
    ]


def main_run() -> str:
    """The run the headline reports, picked by dev nDCG@10 so the test set plays no part in the choice."""
    return max(trained_runs(), key=lambda r: read_result(f"after_{r[0]}")["dev"]["metrics"]["ndcg@10"])[0]


def write_result(name: str, payload: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def read_result(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def teacher_name() -> str:
    """The teacher picked by scripts/choose_teacher.py on dev queries; RMD_TEACHER overrides it."""
    if os.environ.get("RMD_TEACHER"):
        return os.environ["RMD_TEACHER"]
    chosen = read_result("teacher_choice").get("chosen")
    if not chosen:
        raise SystemExit("no candidate teacher beat the student on dev; see results/teacher_choice.json")
    return chosen


def peak_rss_gb() -> float:
    # ru_maxrss is in bytes on macOS and kilobytes on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1e9 if platform.system() == "Darwin" else 1e6)


def machine() -> dict:
    chip = ""
    if platform.system() == "Darwin":
        chip = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    return {"platform": platform.platform(), "chip": chip or platform.processor(), "python": platform.python_version()}


class GpuMemoryPeak:
    """Polls the Metal driver's allocation twice a second; torch.mps has no built-in peak counter."""

    def __init__(self) -> None:
        import threading

        import torch

        self.peak = 0
        self._torch = torch
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        if torch.backends.mps.is_available():
            self._thread.start()

    def _poll(self) -> None:
        while not self._stop.wait(0.5):
            self.peak = max(self.peak, self._torch.mps.driver_allocated_memory())

    def gb(self) -> float | None:
        if not self._torch.backends.mps.is_available():
            return None
        self.peak = max(self.peak, self._torch.mps.driver_allocated_memory())
        return round(self.peak / 1e9, 2)


class Stopwatch:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    def seconds(self) -> float:
        return round(time.perf_counter() - self.start, 1)
