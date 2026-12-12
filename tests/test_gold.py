"""Chấm điểm tập gold (mục 4.4): P/R/F1, macro-F1 cảm xúc, kappa, đọc file nhãn."""
import pandas as pd
import pytest

from aspectrec import gold as G
from aspectrec.aspects import ASPECT_KEYS, ASPECTS


def df(rows):
    return pd.DataFrame(rows, columns=["review_id", "aspect", "polarity"])


def test_score_detection_pair_and_sentiment():
    gold = df([("r1", "battery", "positive"), ("r1", "camera", "negative"), ("r2", "price", "neutral")])
    pred = df([("r1", "battery", "positive"), ("r1", "camera", "positive"), ("r2", "design", "positive")])
    s = G.score(gold, pred, ["r1", "r2"])
    assert (s["detection"]["tp"], s["detection"]["fp"], s["detection"]["fn"]) == (2, 1, 1)
    assert s["pair"]["tp"] == 1 and s["sentiment_n"] == 2


def test_polar_only_drops_neutral():
    gold = df([("r1", "battery", "positive")])
    pred = df([("r1", "battery", "positive"), ("r1", "camera", "neutral")])
    assert G.score(gold, pred, ["r1"], polar_only=True)["detection"]["P"] == 1.0


def test_kappa_perfect_and_chance():
    a = df([("r1", "battery", "positive"), ("r2", "camera", "negative")])
    assert G.kappa(a, a, ["r1", "r2"])["kappa_label"] == pytest.approx(1.0)
    b = df([("r1", "camera", "negative"), ("r2", "battery", "positive")])
    assert G.kappa(a, b, ["r1", "r2"])["kappa_detection"] < 0.5


def test_read_labels_csv_and_bad_value(tmp_path):
    cols = ["review_id", "title", "text"] + [f"{a} ({ASPECTS[a]})" for a in ASPECT_KEYS]
    rows = [["R1", "t", "x"] + ["+", "", "0"] + [""] * (len(ASPECT_KEYS) - 3)]
    p = tmp_path / "nhan.csv"
    pd.DataFrame(rows, columns=cols).to_csv(p, index=False)
    lab = G.read_labels(p)
    assert set(map(tuple, lab.values)) == {("R1", "battery", "positive"), ("R1", "display", "neutral")}
    rows[0][3] = "tốt"
    pd.DataFrame(rows, columns=cols).to_csv(p, index=False)
    with pytest.raises(ValueError):
        G.read_labels(p)
