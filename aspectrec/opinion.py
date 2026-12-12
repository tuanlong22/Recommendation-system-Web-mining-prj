"""Opinion Mining dựa trên từ điển (mục 4.3 của đề xuất).

Cài đặt tham chiếu của các luật bản 2: tách mệnh đề, lọc mệnh đề giao hàng, khớp cụm dài trước,
"fast/slow" + charging -> Battery, từ khóa tự mang cảm xúc, phủ định trong cùng mệnh đề tối đa 4 từ,
điểm theo khoảng cách (Ding, Liu & Yu 2008), gộp ở mức review.

Tách từ bằng regex và lemma đơn giản (bỏ số nhiều). Pipeline thật có thể thay `tokenize`/`lemma`
bằng spaCy mà không đổi phần còn lại. Demo (tab Opinion Mining) gọi trực tiếp `analyze`.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import aspects as A

DEFAULT_LEXICON_DIR = Path(__file__).resolve().parent.parent / "resources" / "opinion-lexicon"

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")
_CLAUSE = re.compile(r"[.!?;\n]+|\b(?:" + "|".join(A.CONTRAST_WORDS) + r")\b", re.IGNORECASE)

# Từ khóa -> khía cạnh; cụm nhiều từ lưu theo tuple token
_SINGLE = {kw: a for a, kws in A.KEYWORDS.items() for kw in kws if " " not in kw}
_PHRASES = {tuple(kw.split()): a for a, kws in A.KEYWORDS.items() for kw in kws if " " in kw}
_IGNORE = {tuple(p.split()) for p in A.PRODUCT_PHRASES + A.IGNORE_PHRASES}
_MAX_PHRASE = max([len(p) for p in _PHRASES] + [len(p) for p in _IGNORE], default=1)


@dataclass
class OpinionHit:
    word: str
    polarity: int  # sau khi xét phủ định
    distance: int
    negated_by: str | None = None


@dataclass
class Mention:
    aspect: str
    keyword: str
    clause: int
    score: float
    hits: list[OpinionHit] = field(default_factory=list)


@dataclass
class Opinion:
    aspect: str
    polarity: str  # positive | negative | neutral
    score: float
    n_mentions: int
    evidence: str


@dataclass
class Clause:
    text: str
    skipped: str | None = None  # lý do bỏ qua, ví dụ "giao hàng/người bán"


@dataclass
class Analysis:
    opinions: list[Opinion]
    mentions: list[Mention]
    clauses: list[Clause]


@lru_cache(maxsize=4)
def load_lexicon(lexicon_dir: str | Path | None = None) -> dict[str, int]:
    """Đọc Opinion Lexicon của Hu & Liu và trộn với từ điển theo miền. Trả về {từ: +1/-1}."""
    d = Path(lexicon_dir) if lexicon_dir else DEFAULT_LEXICON_DIR

    def read(name: str) -> set[str]:
        lines = (d / name).read_text(encoding="latin-1").splitlines()
        return {w.strip() for w in lines if w.strip() and not w.startswith(";")}

    pol = {w: 1 for w in read("positive-words.txt")}
    pol.update({w: -1 for w in read("negative-words.txt")})
    pol.update(A.DOMAIN_LEXICON)
    pol.update(A.SELF_POLAR)
    return pol


_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")


def clean(text: str) -> str:
    """Bỏ HTML trong review Amazon: <br /> -> xuống dòng (cũng là ranh giới mệnh đề), giải mã &#34;..."""
    return html.unescape(_TAG.sub(" ", _BR.sub("\n", text)))


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("’", "'"))


def lemma(tok: str) -> str:
    if tok in _SINGLE:
        return tok
    if tok.endswith("ies") and tok[:-3] + "y" in _SINGLE:
        return tok[:-3] + "y"
    if tok.endswith("es") and tok[:-2] in _SINGLE:
        return tok[:-2]
    if tok.endswith("s") and tok[:-1] in _SINGLE:
        return tok[:-1]
    return tok


def is_negation(tok: str) -> bool:
    return tok in A.NEGATIONS or tok.endswith("n't")


def split_clauses(text: str) -> list[str]:
    return [c.strip() for c in _CLAUSE.split(text) if c and c.strip()]


def _find_mentions(toks: list[str]) -> list[tuple[int, int, str, str]]:
    """Trả về (start, end, aspect, keyword); cụm dài được ưu tiên, không chồng lấn."""
    out, p = [], 0
    lem = [lemma(t) for t in toks]
    sing = [t[:-1] if t.endswith("s") and len(t) > 3 else t for t in toks]
    while p < len(toks):
        for n in range(min(_MAX_PHRASE, len(toks) - p), 1, -1):
            if tuple(sing[p:p + n]) in _IGNORE:  # tên sản phẩm ("screen protector"): bỏ qua cả cụm
                p += n
                break
            key = tuple(lem[p:p + n])
            if key in _PHRASES:
                out.append((p, p + n, _PHRASES[key], " ".join(key)))
                p += n
                break
        else:
            if lem[p] in _SINGLE:
                out.append((p, p + 1, _SINGLE[lem[p]], lem[p]))
            p += 1
    # "fast/slow" cạnh từ sạc: không tạo lượt nhắc Performance (chỉ còn là từ cảm xúc cho Battery)
    near_charge = {i for i, t in enumerate(toks) if t in A.CHARGE_WORDS}
    out = [m for m in out if not (m[3] in A.SPEED_WORDS and any(abs(m[0] - j) <= 2 for j in near_charge))]
    # "looks cheap", "cheap plastic": nói về chất lượng -> Durability
    return [(s, e, "durability", kw) if kw == "cheap" and _cheap_means_quality(toks, s) else (s, e, a, kw)
            for s, e, a, kw in out]


def _cheap_means_quality(toks: list[str], p: int) -> bool:
    return bool(A.CHEAP_QUALITY_BEFORE.intersection(toks[max(0, p - 2):p])) or (
        p + 1 < len(toks) and toks[p + 1] in A.CHEAP_QUALITY_AFTER)


def _negation(toks: list[str], q: int) -> str | None:
    for t in toks[max(0, q - A.NEGATION_WINDOW):q]:
        if is_negation(t):
            return t
    return None


def _self_polarity(toks, start, keyword, pol) -> int | None:
    if keyword in A.SELF_POLAR:
        return A.SELF_POLAR[keyword]
    if keyword in A.VERB_SELF_POLAR:  # "fits my phone" (động từ) chứ không phải "great fit" (danh từ)
        prev = toks[start - 1] if start else ""
        # "to fit" (động từ nguyên mẫu: "allow the camera to fit") không phải nhận xét
        if prev not in A.DETERMINERS and prev not in pol and prev != "to":
            return A.VERB_SELF_POLAR[keyword]
    return None


def _word_polarity(toks, q, keyword, pol) -> int | None:
    w = toks[q]
    if w == "like" and ((q and toks[q - 1] in A.LIKE_PREV) or (q + 1 < len(toks) and toks[q + 1] in A.LIKE_NEXT)):
        return None  # "looks like", "like to"
    if w in A.DAMAGE_INTENSIFIERS and A.DAMAGE_WORDS.intersection(toks[max(0, q - 2):q]):
        return -1  # "broke easily"
    return A.CONTEXT_RULES.get(w, {}).get(keyword, pol.get(w))


def _score_mention(toks, start, end, keyword, pol) -> tuple[float, list[OpinionHit]]:
    hits: list[OpinionHit] = []
    s = _self_polarity(toks, start, keyword, pol)
    if s:  # từ khóa tự mang cảm xúc, khoảng cách 1
        neg = _negation(toks, start)
        hits.append(OpinionHit(toks[start], -s if neg else s, 1, neg))
    lo, hi = max(0, start - A.OPINION_WINDOW), min(len(toks), end + A.OPINION_WINDOW)
    for q in range(lo, hi):
        if start <= q < end:
            continue
        w = toks[q]
        s = _word_polarity(toks, q, keyword, pol)
        if not s:
            continue
        dist = start - q if q < start else q - end + 1
        if w in A.NEAR_CONTEXT_WORDS and dist > A.NEAR_CONTEXT_DISTANCE:
            continue
        neg = _negation(toks, q)
        hits.append(OpinionHit(w, -s if neg else s, dist, neg))
    return sum(h.polarity / h.distance for h in hits), hits


def analyze(text: str, lexicon: dict[str, int] | None = None) -> Analysis:
    """Phân tích một review (title + text). Không suy cảm xúc từ số sao."""
    pol = lexicon if lexicon is not None else load_lexicon()
    clauses, mentions = [], []
    for ci, clause in enumerate(split_clauses(clean(text))):
        toks = tokenize(clause)
        if A.SHIPPING_WORDS.intersection(toks):
            clauses.append(Clause(clause, "giao hàng / người bán"))
            continue
        clauses.append(Clause(clause))
        for start, end, aspect, kw in _find_mentions(toks):
            sc, hits = _score_mention(toks, start, end, kw, pol)
            mentions.append(Mention(aspect, kw, ci, sc, hits))

    agg: dict[str, list] = {}
    for m in mentions:  # gộp ở mức review; bằng chứng = mệnh đề có |điểm| lớn nhất
        cur = agg.setdefault(m.aspect, [0.0, 0, None, -1.0])
        cur[0] += m.score
        cur[1] += 1
        if abs(m.score) > cur[3]:
            cur[2], cur[3] = clauses[m.clause].text, abs(m.score)
    opinions = [
        Opinion(a, "positive" if v[0] > 0 else "negative" if v[0] < 0 else "neutral", round(v[0], 4), v[1], v[2])
        for a, v in agg.items()
    ]
    opinions.sort(key=lambda o: A.ASPECT_KEYS.index(o.aspect))
    return Analysis(opinions, mentions, clauses)


def extract(text: str, lexicon: dict[str, int] | None = None) -> list[dict]:
    """Đầu ra dạng mục 4.1: danh sách {aspect, polarity, score, evidence}."""
    return [
        {"aspect": o.aspect, "polarity": o.polarity, "score": o.score, "evidence": o.evidence}
        for o in analyze(text, lexicon).opinions
    ]
