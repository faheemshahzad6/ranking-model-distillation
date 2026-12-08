import random

import pytest

from rmd.data import doc_text, drop_overlapping_queries, parse_qrels, sample_fraction, split_off
from rmd.mining import merge_candidates, select_listwise


def test_parse_qrels_casts_ids_to_str():
    rows = [{"query-id": 8, "corpus-id": 566392, "score": 1}, {"query-id": 8, "corpus-id": 65404, "score": 1}]
    assert parse_qrels(rows) == {"8": {"566392": 1, "65404": 1}}


def test_doc_text_skips_empty_title():
    assert doc_text("", " body ") == "body"
    assert doc_text("Title", "body") == "Title body"
    assert doc_text(None, None) == ""


def test_drop_overlapping_queries_ignores_case_and_punctuation():
    queries = {"t1": "What is a 401(k)?", "t2": "How do bonds work", "h1": "what is a 401 k"}
    assert drop_overlapping_queries(["t1", "t2"], ["h1"], queries) == ["t2"]


def test_sample_fraction_is_seeded_and_nested():
    ids = [str(i) for i in range(100)]
    quarter, half = sample_fraction(ids, 0.25, 7), sample_fraction(ids, 0.5, 7)
    assert len(quarter) == 25 and len(half) == 50
    assert set(quarter) <= set(half)
    assert sample_fraction(list(reversed(ids)), 0.5, 7) == half  # input order does not matter
    with pytest.raises(ValueError):
        sample_fraction(ids, 0, 7)


def test_merge_candidates_keeps_first_occurrence_order():
    assert merge_candidates([3, 1, 2], [2, 5, 3, 6]) == [3, 1, 2, 5, 6]


def test_select_listwise_puts_teacher_top_first_and_sorts_rest():
    cands = [10, 11, 12, 13, 14, 15]
    scores = [0.1, 5.0, -2.0, 3.0, 1.0, 0.5]
    ids, picked = select_listwise(cands, scores, 3, random.Random(0))
    assert ids[0] == 11 and picked[0] == 5.0
    assert len(ids) == 4 and len(set(ids)) == 4
    assert picked[1:] == sorted(picked[1:], reverse=True)
    assert all(scores[cands.index(i)] == s for i, s in zip(ids, picked, strict=True))


def test_select_listwise_needs_enough_candidates():
    assert select_listwise([1, 2], [0.0, 1.0], 3, random.Random(0)) is None
    with pytest.raises(ValueError):
        select_listwise([1, 2], [0.0], 1, random.Random(0))


def test_split_off_is_seeded_disjoint_and_order_free():
    ids = [str(i) for i in range(50)]
    dev, rest = split_off(ids, 10, 3)
    assert len(dev) == 10 and len(rest) == 40 and not set(dev) & set(rest)
    assert split_off(list(reversed(ids)), 10, 3) == (dev, rest)
    with pytest.raises(ValueError):
        split_off(ids, 50, 3)
