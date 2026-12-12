"""Sinh lời giải thích theo mẫu cố định (mục 9.1 của đề xuất). Không bịa: thiếu bằng chứng thì nói rõ."""
from __future__ import annotations

from dataclasses import dataclass

from .aspects import ASPECTS

FALLBACK = "Gợi ý dựa trên hành vi của người dùng tương tự."


@dataclass
class Explanation:
    aspect: str | None
    contribution: float
    item_quote: str | None
    user_quote: str | None
    text: str


def explain(user_w: dict[str, float], item_s: dict[str, float],
            item_quotes: dict[str, str], user_quotes: dict[str, str] | None = None) -> Explanation:
    """Chọn a* có w_u(a)·s_i(a) lớn nhất với s_i(a) > 0 và có câu bằng chứng dương của sản phẩm."""
    cands = sorted(
        ((user_w.get(a, 0.0) * s, a) for a, s in item_s.items() if s > 0 and user_w.get(a, 0.0) > 0),
        reverse=True,
    )
    for contrib, a in cands:
        quote = item_quotes.get(a)
        if not quote:
            continue
        label = ASPECTS[a].lower()
        text = f'Gợi ý vì bạn hay nhắc tới **{label}**; người mua sản phẩm này nói: "{quote}"'
        return Explanation(a, contrib, quote, (user_quotes or {}).get(a), text)
    return Explanation(None, 0.0, None, None, FALLBACK)
