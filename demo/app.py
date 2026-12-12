"""Demo AspectRec (mục 9.2 của đề xuất).

Chỉ đọc kết quả tính sẵn (thư mục artifact theo `aspectrec.schema`), không chạy mô hình.
Riêng tab Opinion Mining chạy trực tiếp vì phương pháp từ điển rất nhẹ.

Chạy:  streamlit run demo/app.py
Nguồn dữ liệu, theo thứ tự ưu tiên:
  1. biến môi trường ASPECTREC_ARTIFACTS=<thư mục>
  2. artifacts/demo/ (nếu có meta.json)
  3. dữ liệu giả sinh trong bộ nhớ (aspectrec.fake)
"""
from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from aspectrec import fake, opinion, schema  # noqa: E402
from aspectrec.aspects import ASPECT_KEYS, ASPECTS, LEXICON_VERSION  # noqa: E402
from aspectrec.explain import explain  # noqa: E402

# Bảng màu chuẩn (thứ tự cố định; 3 ô đầu phân biệt được với người mù màu)
COMPONENTS = {  # cột đóng góp -> (nhãn, màu)
    "c_lightgcn": ("LightGCN", "#257de0"),
    "c_ppr": ("PPR", "#f47230"),
    "c_aspect": ("Khớp khía cạnh", "#00b894"),
    "c_quality": ("Q(i)", "#f2a600"),
}
POS_BG, NEG_BG, INK = "#cce3fd", "#fbd5d5", "#191919"
GROUP_VI = {"sparse": "thưa", "dense": "dày"}
EXAMPLE = ("The battery easily lasts two days, but the camera is not great in low light. "
           "Fast shipping! It doesn't feel or look cheap and the cable fits perfectly.")

st.set_page_config(page_title="AspectRec — demo", page_icon="📱", layout="wide")


# ---------------------------------------------------------------- dữ liệu
def artifact_dir() -> str | None:
    env = os.environ.get("ASPECTREC_ARTIFACTS")
    if env:
        return env
    d = ROOT / "artifacts" / "demo"
    return str(d) if (d / "meta.json").exists() else None


@st.cache_data(show_spinner="Đang nạp dữ liệu…")
def load_data(path: str | None):
    tables, meta = schema.load(path) if path else fake.make()
    errors = schema.validate(tables, meta)
    ra = tables["review_aspects"]
    pos = ra[ra.polarity == "positive"].sort_values("score", ascending=False)
    item_quotes = nested(pos.drop_duplicates(["item_id", "aspect"]), "item_id", "evidence")
    ra_abs = ra.assign(a=ra.score.abs()).sort_values("a", ascending=False)
    user_quotes = nested(ra_abs.drop_duplicates(["user_id", "aspect"]), "user_id", "evidence")
    up = nested(tables["user_profile"], "user_id", "w")
    ip = nested(tables["item_profile"], "item_id", "s")
    return tables, meta, errors, item_quotes, user_quotes, up, ip


def nested(df: pd.DataFrame, key: str, value: str) -> dict[str, dict[str, object]]:
    """{key: {aspect: value}}; tính một lần trong load_data (được cache) để mỗi thao tác không phải dựng lại."""
    out: dict[str, dict[str, object]] = {}
    for k, a, v in zip(df[key], df.aspect, df[value], strict=True):
        out.setdefault(k, {})[a] = v
    return out


tables, meta, errors, ITEM_Q, USER_Q, UP, IP = load_data(artifact_dir())
users, items, hist, recs = tables["users"], tables["items"], tables["history"], tables["recs"]
ITEMS = items.set_index("item_id")


def rec_table(model: str, user: str) -> pd.DataFrame:
    r = recs[(recs.model == model) & (recs.user_id == user)].sort_values("rank")
    r = r.join(ITEMS[["title", "group", "n_train"]], on="item_id")
    r["Nhóm"] = r.group.map(GROUP_VI)
    return r


def short(s: str, n: int = 34) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


# ---------------------------------------------------------------- thanh bên
st.sidebar.title("AspectRec")
st.sidebar.caption("Gợi ý theo khía cạnh cho sản phẩm thưa tương tác")
if meta.get("is_fake"):
    st.sidebar.warning("Đang dùng **dữ liệu giả**. Không dùng số liệu này trong báo cáo.", icon="⚠️")
else:
    st.sidebar.success(f"Dữ liệu thật: `{artifact_dir()}`")
if errors:
    st.sidebar.error("Artifact không đúng schema:\n\n" + "\n".join(f"- {e}" for e in errors[:8]))

only_sparse = st.sidebar.checkbox("Chỉ người dùng có sản phẩm thưa trong top-10 của E", value=False)
user_opts = sorted(users.user_id)
if only_sparse:
    e = recs[recs.model == "E"].join(ITEMS.group, on="item_id")
    user_opts = sorted(set(e[e.group == "sparse"].user_id)) or user_opts
n_hist = users.set_index("user_id").n_train
user = st.sidebar.selectbox("Người dùng", user_opts, format_func=lambda u: f"{u} · {n_hist.get(u, 0)} tương tác train")
models = [m for m in schema.MODELS if m in set(recs.model) and m != "E"]
cmp_model = st.sidebar.selectbox("Mô hình so sánh với E", models, index=models.index("A") if "A" in models else 0,
                                 format_func=lambda m: f"{m} — {schema.MODELS[m]}")
st.sidebar.caption(f"Tham số: {meta.get('params', {})} · train trước {meta.get('train_end', '?')}")

tab_rec, tab_cmp, tab_om, tab_res = st.tabs(["Gợi ý", "So sánh mô hình", "Opinion Mining", "Kết quả"])

# ---------------------------------------------------------------- tab 1: gợi ý của E
with tab_rec:
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Hồ sơ khía cạnh")
        w = UP.get(user, {})
        if w:
            prof = pd.DataFrame({"Khía cạnh": [ASPECTS[a] for a in ASPECT_KEYS],
                                 "w": [w.get(a, 0.0) for a in ASPECT_KEYS]})
            chart = alt.Chart(prof).mark_bar(color="#257de0", cornerRadiusEnd=4).encode(
                x=alt.X("w:Q", title="Mức quan tâm w_u(a)", axis=alt.Axis(format=".0%")),
                y=alt.Y("Khía cạnh:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)),
                tooltip=[alt.Tooltip("Khía cạnh:N"), alt.Tooltip("w:Q", format=".1%")],
            ).properties(height=300)
            st.altair_chart(chart, width="stretch")
        else:
            st.info("Người dùng này chưa có hồ sơ khía cạnh (review không nhắc khía cạnh nào).")
        st.subheader("Lịch sử train")
        h = hist[hist.user_id == user].join(ITEMS[["title", "group"]], on="item_id").sort_values("timestamp")
        st.dataframe(
            pd.DataFrame({"Ngày": h.timestamp.dt.date, "Sản phẩm": h.title, "Sao": h.rating,
                          "Nhóm": h.group.map(GROUP_VI)}),
            hide_index=True, width="stretch",
        )

    with right:
        st.subheader("Top-10 của hệ thống E")
        top = rec_table("E", user)
        if top.empty:
            st.info("Không có gợi ý của E cho người dùng này.")
        else:
            long = top.melt(id_vars=["rank", "title"], value_vars=[c for c in COMPONENTS if top[c].notna().any()],
                            var_name="col", value_name="v").dropna()
            long["Thành phần"] = long.col.map(lambda c: COMPONENTS[c][0])
            long["Sản phẩm"] = long["rank"].astype(str) + ". " + long.title.map(short)
            used = [COMPONENTS[c] for c in COMPONENTS if c in set(long.col)]
            order = (top["rank"].astype(str) + ". " + top.title.map(short)).tolist()
            bars = alt.Chart(long).mark_bar(cornerRadius=2).encode(
                x=alt.X("v:Q", title="Đóng góp vào điểm (trọng số × z-score)"),
                y=alt.Y("Sản phẩm:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                color=alt.Color("Thành phần:N",
                                scale=alt.Scale(domain=[u[0] for u in used], range=[u[1] for u in used]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["Sản phẩm:N", "Thành phần:N", alt.Tooltip("v:Q", format="+.2f", title="Đóng góp")],
            )
            zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888").encode(x="x:Q")
            st.altair_chart((bars + zero).properties(height=340), width="stretch")

            st.subheader("Lời giải thích")
            for r in top.itertuples():
                ex = explain(UP.get(user, {}), IP.get(r.item_id, {}), ITEM_Q.get(r.item_id, {}), USER_Q.get(user, {}))
                with st.container(border=True):
                    st.markdown(f"**{r.rank}. {html.escape(r.title)}** · nhóm {r.Nhóm} ({r.n_train} tương tác train)"
                                f" · điểm {r.score:+.2f}")
                    st.markdown(ex.text)
                    if ex.user_quote:
                        st.caption(f'Bạn từng viết: "{ex.user_quote}"')
                    s = IP.get(r.item_id, {})
                    if s:
                        st.caption("Cảm xúc theo khía cạnh: " + " · ".join(
                            f"{ASPECTS[a]} {s[a]:+.2f}" for a in ASPECT_KEYS if a in s))

# ---------------------------------------------------------------- tab 2: so sánh
with tab_cmp:
    st.subheader(f"{cmp_model} ({schema.MODELS[cmp_model]})  so với  E ({schema.MODELS['E']})")
    a_tab, e_tab = rec_table(cmp_model, user), rec_table("E", user)
    c1, c2, c3 = st.columns(3)
    c1.metric(f"SP thưa trong top-10 của {cmp_model}", int((a_tab.group == "sparse").sum()))
    c2.metric("SP thưa trong top-10 của E", int((e_tab.group == "sparse").sum()))
    c3.metric("Số sản phẩm trùng", len(set(a_tab.item_id) & set(e_tab.item_id)))

    def styled(t: pd.DataFrame):
        view = t[["rank", "title", "Nhóm", "score"]].rename(columns={"rank": "#", "title": "Sản phẩm", "score": "Điểm"})
        return view.style.apply(
            lambda row: [f"background-color: {POS_BG}; color: {INK}" if row["Nhóm"] == "thưa" else ""] * len(row),
            axis=1).format({"Điểm": "{:+.2f}"})

    col_a, col_e = st.columns(2)
    col_a.markdown(f"**{cmp_model}**")
    col_a.dataframe(styled(a_tab), hide_index=True, width="stretch")
    col_e.markdown("**E**")
    col_e.dataframe(styled(e_tab), hide_index=True, width="stretch")
    st.caption("Dòng tô nền là sản phẩm thuộc nhóm thưa (1–5 tương tác train); cột Nhóm ghi rõ nhóm.")

# ---------------------------------------------------------------- tab 3: opinion mining trực tiếp
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*")


def highlight(text: str, ms: list[opinion.Mention]) -> str:
    kw = {w for m in ms for w in m.keyword.split()}
    asp_of = {w: m.aspect for m in ms for w in m.keyword.split()}
    ops = {h.word: h.polarity for m in ms for h in m.hits}
    negs = {h.negated_by for m in ms for h in m.hits if h.negated_by}
    out, last = [], 0
    for mt in _WORD.finditer(text):
        tok = mt.group().lower().replace("’", "'")
        out.append(html.escape(text[last:mt.start()]))
        word, lem = html.escape(mt.group()), opinion.lemma(tok)
        if tok in ops:
            bg, sign = (POS_BG, "+") if ops[tok] > 0 else (NEG_BG, "−")
            word = (f'<span style="background:{bg};color:{INK};border-radius:3px;padding:0 2px">{word}</span>'
                    f'<sup>{sign}</sup>')
        if lem in kw or tok in kw:
            word = (f'<b style="border-bottom:2px solid #257de0">{word}</b>'
                    f'<sub style="color:gray">{html.escape(ASPECTS[asp_of.get(lem, asp_of.get(tok))])}</sub>')
        elif tok in negs:
            word = f'<u style="text-decoration-style:wavy">{word}</u><sup>¬</sup>'
        out.append(word)
        last = mt.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


with tab_om:
    st.subheader("Thử Opinion Mining dựa trên từ điển")
    st.caption(f"Dán một review tiếng Anh. Luật Opinion Mining {LEXICON_VERSION} (mục 4.3 của đề xuất); "
               "chạy trực tiếp, không cần mô hình.")
    txt = st.text_area("Review", EXAMPLE, height=110)
    res = opinion.analyze(txt)
    if res.opinions:
        st.dataframe(pd.DataFrame([{
            "Khía cạnh": ASPECTS[o.aspect], "Cảm xúc": {"positive": "tích cực", "negative": "tiêu cực",
                                                         "neutral": "trung tính"}[o.polarity],
            "Điểm": round(o.score, 3), "Số lần nhắc": o.n_mentions, "Bằng chứng": o.evidence,
        } for o in res.opinions]), hide_index=True, width="stretch")
    else:
        st.info("Không phát hiện khía cạnh nào. Không nhắc khác với trung tính: review này không vào hồ sơ.")
    st.markdown("**Từng mệnh đề**")
    for ci, cl in enumerate(res.clauses):
        if cl.skipped:
            st.markdown(f"- ~~{html.escape(cl.text)}~~ — bỏ qua ({cl.skipped})")
        else:
            st.markdown("- " + highlight(cl.text, [m for m in res.mentions if m.clause == ci]),
                        unsafe_allow_html=True)
    st.caption("Gạch chân xanh = từ khía cạnh; nền xanh ⁺ = từ cảm xúc dương; nền đỏ ⁻ = từ cảm xúc âm "
               "(dấu đã tính phủ định); gạch sóng ¬ = từ phủ định.")
    with st.expander("Chi tiết từng lượt nhắc (điểm = Σ ±1/khoảng cách)"):
        st.dataframe(pd.DataFrame([{
            "Mệnh đề": m.clause + 1, "Khía cạnh": ASPECTS[m.aspect], "Từ khóa": m.keyword, "Điểm": round(m.score, 3),
            "Từ cảm xúc": ", ".join(
                f"{h.word}({h.polarity:+d}, d={h.distance}{', phủ định: ' + h.negated_by if h.negated_by else ''})"
                for h in m.hits),
        } for m in res.mentions]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- tab 4: bảng kết quả
with tab_res:
    st.subheader("Chỉ số theo nhóm sản phẩm")
    met = tables.get("metrics")
    if met is None or met.empty:
        st.info("Chưa có bảng metrics trong artifact.")
    else:
        if meta.get("is_fake"):
            st.warning("Số liệu sinh từ dữ liệu giả, chỉ để kiểm tra giao diện.", icon="⚠️")
        metric_opts = list(dict.fromkeys(met.metric))
        chosen = st.multiselect("Chỉ số", metric_opts,
                                default=[m for m in ("ndcg@10", "recall@100") if m in metric_opts])
        piv = met[met.metric.isin(chosen)].pivot_table(index="model", columns=["metric", "group"], values="value")
        order = [m for m in schema.MODELS if m in piv.index]
        piv = piv.reindex(order)
        piv.index = [f"{m} — {schema.MODELS[m]}" for m in piv.index]
        st.dataframe(piv.style.format("{:.4f}"), width="stretch")
        st.caption("all = mọi đáp án; sparse = 1–5 tương tác train; dense = > 5. best_rank là trung vị thứ hạng.")
