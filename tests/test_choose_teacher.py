import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "choose_teacher.py"
spec = importlib.util.spec_from_file_location("choose_teacher", SCRIPT)
choose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(choose)


def teacher(ndcg: float, speed: float) -> dict:
    return {"metrics": {"ndcg@10": ndcg}, "pairs_per_second": speed}


def test_pick_best_eligible_teacher():
    teachers = {"slow": teacher(0.80, 5), "good": teacher(0.75, 50), "weak": teacher(0.705, 90)}
    assert choose.pick(0.70, teachers) == "good"  # slow is too slow, weak gains less than MIN_GAIN


def test_pick_none_when_no_teacher_beats_student():
    assert choose.pick(0.70, {"a": teacher(0.69, 100)}) is None
