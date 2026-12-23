"""Demo AspectRec (mục 9.2 của đề xuất).

Chỉ đọc kết quả tính sẵn (thư mục artifact theo `aspectrec.schema`), không chạy mô hình.
Riêng trang Opinion Mining chạy trực tiếp vì phương pháp từ điển rất nhẹ.

Chạy:  streamlit run demo/app.py
Nguồn dữ liệu, theo thứ tự ưu tiên:
  1. biến môi trường ASPECTREC_ARTIFACTS=<thư mục>
  2. artifacts/demo/ (nếu có meta.json)
  3. dữ liệu giả sinh trong bộ nhớ (aspectrec.fake)
"""
from __future__ import annotations

import base64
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
COMP3 = {"c_lightgcn": "blue", "c_ppr": "orange", "c_aspect": "green"}  # ba thành phần của E -> màu chữ trên thẻ
PAGES = ["Gợi ý cho người dùng", "So sánh mô hình", "Opinion Mining", "Kết quả"]
NO_IMAGE = ROOT / "demo" / "assets" / "no_image.png"
# ImageColumn không đọc được file trên máy chủ, nên trong bảng phải nhúng ảnh thay thế dạng data URI
NO_IMAGE_URI = "data:image/png;base64," + base64.b64encode(NO_IMAGE.read_bytes()).decode()
IMG_COL = {"Ảnh": st.column_config.ImageColumn("Ảnh", width="small")}
CMP_COLS = {**IMG_COL, "Sản phẩm": st.column_config.TextColumn("Sản phẩm", width=190)}  # tên dài không đẩy mất cột Điểm
POS_BG, NEG_BG, INK = "#cce3fd", "#fbd5d5", "#191919"
GROUP_VI = {"sparse": "thưa", "dense": "dày"}
EXAMPLE = ("The battery easily lasts two days, but the camera is not great in low light. "
           "Fast shipping! It doesn't feel or look cheap and the cable fits perfectly.")

st.set_page_config(page_title="AspectRec — demo", page_icon="📱", layout="wide")
# Ảnh sản phẩm có tỷ lệ khác nhau: ép về khung vuông nền trắng để các thẻ thẳng hàng
st.html("<style>[data-testid='stImage'] img"
        "{aspect-ratio:1;object-fit:contain;background:#fff;border-radius:6px}</style>")


# ---------------------------------------------------------------- dữ liệu
def artifact_dir() -> str | None:
    env = os.environ.get("ASPECTREC_ARTIFACTS")
    if env:
        return env
    d = ROOT / "artifacts" / "demo"
    return str(d) if (d / "meta.json").exists() else None


# cache_resource: mọi lượt chạy dùng chung một bản chỉ đọc. cache_data chép lại cả bộ dữ liệu mỗi lần đổi người dùng,
# và callback của các nút giữ các bản chép đó lại trong bộ nhớ. Không sửa trực tiếp các bảng trả về.
@st.cache_resource(show_spinner="Đang nạp dữ liệu…")
def load_data(path: str | None):
    tables, meta = schema.load(path) if path else fake.make()
    errors = schema.validate(tables, meta)
    ra = tables["review_aspects"]
    pos = ra[ra.polarity == "positive"].sort_values("score", ascending=False)
    best = pos.drop_duplicates(["item_id", "aspect"])
    item_quotes, quote_dates = nested(best, "item_id", "evidence"), nested(best, "item_id", "timestamp")
    ra_abs = ra.assign(a=ra.score.abs()).sort_values("a", ascending=False)
    user_quotes = nested(ra_abs.drop_duplicates(["user_id", "aspect"]), "user_id", "evidence")
    up = nested(tables["user_profile"], "user_id", "w")
    ip = nested(tables["item_profile"], "item_id", "s")
    return tables, with_meta(tables), meta, errors, item_quotes, quote_dates, user_quotes, up, ip


def with_meta(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Bảng items kèm tên thật, ảnh và thương hiệu nếu có item_meta; thiếu thì giữ mã ASIN."""
    items, im = tables["items"], tables.get("item_meta")
    if im is None:
        return items.assign(image_url=pd.NA, store=pd.NA)
    items = items.rename(columns={"title": "ma"}).merge(im, on="item_id", how="left")
    return items.assign(title=items.title.fillna(items.ma)).drop(columns="ma")


def nested(df: pd.DataFrame, key: str, value: str) -> dict[str, dict[str, object]]:
    """{key: {aspect: value}}; tính một lần trong load_data (được cache) để mỗi thao tác không phải dựng lại."""
    out: dict[str, dict[str, object]] = {}
    for k, a, v in zip(df[key], df.aspect, df[value], strict=True):
        out.setdefault(k, {})[a] = v
    return out


tables, items, meta, errors, ITEM_Q, QUOTE_DATE, USER_Q, UP, IP = load_data(artifact_dir())
users, hist, recs = tables["users"], tables["history"], tables["recs"]
ITEMS = items.set_index("item_id")


def rec_table(model: str, user: str) -> pd.DataFrame:
    r = recs[(recs.model == model) & (recs.user_id == user)].sort_values("rank")
    r = r.join(ITEMS[["title", "group", "n_train", "image_url", "store"]], on="item_id")
    r["Nhóm"] = r.group.map(GROUP_VI)
    return r


def short(s: str, n: int = 34) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def md(s: str) -> str:
    """Tên sản phẩm và câu review là văn bản thô: chặn các ký tự Markdown hiểu thành định dạng."""
    return re.sub(r"([\\`*_{}\[\]<>$~:#|])", r"\\\1", s)


def anh(url, trong_bang: bool = False) -> str:
    if isinstance(url, str) and url:
        return url
    return NO_IMAGE_URI if trong_bang else str(NO_IMAGE)


def nhan_nhom(group: str) -> str:
    return ":orange-badge[Ít tương tác]" if group == "sparse" else ":gray-badge[Phổ biến]"


# ---------------------------------------------------------------- thanh bên
st.sidebar.title("AspectRec")
st.sidebar.caption("Gợi ý theo khía cạnh cho sản phẩm thưa tương tác")
if meta.get("is_fake"):
    st.sidebar.warning("Đang dùng **dữ liệu giả**. Không dùng số liệu này trong báo cáo.", icon="⚠️")
else:
    # Chỉ in tên thư mục, không in đường dẫn đầy đủ để ảnh chụp không lộ đường dẫn máy cá nhân
    st.sidebar.success(f"Dữ liệu thật: `{'/'.join(Path(artifact_dir()).parts[-2:])}`")
if errors:
    st.sidebar.error("Artifact không đúng schema:\n\n" + "\n".join(f"- {e}" for e in errors[:8]))

page = st.sidebar.radio("Trang", PAGES)
only_sparse = st.sidebar.checkbox("Chỉ người dùng có sản phẩm thưa trong top-10 của E", value=False)
user_opts = sorted(users.user_id)
if only_sparse:
    e = recs[recs.model == "E"].join(ITEMS.group, on="item_id")
    user_opts = sorted(set(e[e.group == "sparse"].user_id)) or user_opts
n_hist = users.set_index("user_id").n_train
user = st.sidebar.selectbox("Người dùng", user_opts, format_func=lambda u: f"{u} · {n_hist.get(u, 0)} tương tác train")
user_hist = (hist[hist.user_id == user].join(ITEMS[["title", "group", "image_url"]], on="item_id")
             .sort_values("timestamp", ascending=False))
m1, m2 = st.sidebar.columns(2)
m1.metric("Lượt mua (train)", int(n_hist.get(user, 0)))
m2.metric("SP ít tương tác", int((user_hist.group == "sparse").sum()))
st.sidebar.metric("Khía cạnh có hồ sơ", f"{sum(v > 0 for v in UP.get(user, {}).values())}/{len(ASPECT_KEYS)}")
if page == PAGES[1]:
    models = [m for m in schema.MODELS if m in set(recs.model) and m != "E"]
    cmp_model = st.sidebar.selectbox("Mô hình so sánh với E", models, index=models.index("A") if "A" in models else 0,
                                     format_func=lambda m: f"{m} — {schema.MODELS[m]}")
PARAMS = meta.get("params", {})
BETA, GAMMA, K = (PARAMS.get(p, "?") for p in ("beta", "gamma", "k"))
LAM = PARAMS.get("lam", PARAMS.get("lambda", "?"))
ngay_chia = pd.Timestamp(meta["train_end"]).strftime("%d/%m/%Y") if meta.get("train_end") else "?"
st.sidebar.caption(f"Tham số: β = {BETA}, γ = {GAMMA}, λ = {LAM}, k = {K} · train trước {ngay_chia}")


# ---------------------------------------------------------------- trang 1: gợi ý của E theo 5 bước
def buoc_1_nguoi_dung():
    st.subheader("① Chọn người dùng")
    ma = user if len(user) <= 12 else f"{user[:6]}…{user[-3:]}"
    st.markdown(f"Người dùng **{ma}** · **{n_hist.get(user, 0)}** lượt mua trong dữ liệu train. Mua gần đây nhất:")
    for col, r in zip(st.columns(8, gap="small"), user_hist.head(8).itertuples(), strict=False):
        col.image(anh(r.image_url), width=90)
        col.caption(md(short(r.title, 28)), help=md(r.title))
        if r.group == "sparse":
            col.markdown(nhan_nhom(r.group))
    with st.expander("Xem toàn bộ lịch sử"):
        st.dataframe(
            pd.DataFrame({"Ảnh": [anh(u, True) for u in user_hist.image_url], "Ngày": user_hist.timestamp.dt.date,
                          "Sản phẩm": user_hist.title, "Sao": user_hist.rating, "Nhóm": user_hist.group.map(GROUP_VI)}),
            hide_index=True, width="stretch", column_config=IMG_COL)


def buoc_2_so_thich():
    st.subheader("② Phân tích sở thích")
    w = UP.get(user, {})
    top3 = sorted((a for a in w if w[a] > 0), key=lambda a: -w[a])[:3]
    if not top3:
        st.info("Người dùng này chưa có hồ sơ khía cạnh (review không nhắc khía cạnh nào). "
                "Bước 5 sẽ dùng câu giải thích dự phòng.")
        return
    st.markdown("Quan tâm nhất: " + " ".join(f":blue-badge[{ASPECTS[a]} {w[a]:.0%}]" for a in top3))
    if quote := USER_Q.get(user, {}).get(top3[0]):
        st.caption(f'Bạn từng viết về {ASPECTS[top3[0]].lower()}: "{md(quote)}"')
    with st.expander(f"Xem đủ {len(ASPECT_KEYS)} khía cạnh"):
        prof = pd.DataFrame({"Khía cạnh": [ASPECTS[a] for a in ASPECT_KEYS], "w": [w.get(a, 0.0) for a in ASPECT_KEYS]})
        st.altair_chart(alt.Chart(prof).mark_bar(color="#257de0", cornerRadiusEnd=4).encode(
            x=alt.X("w:Q", title="Mức quan tâm w_u(a)", axis=alt.Axis(format=".0%")),
            y=alt.Y("Khía cạnh:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)),
            tooltip=[alt.Tooltip("Khía cạnh:N"), alt.Tooltip("w:Q", format=".1%")],
        ).properties(height=300), width="stretch")


def buoc_3_mo_hinh():
    st.subheader("③ Recommendation")
    o = [("blue", "LightGCN", "Người mua giống bạn đã mua gì", "Trọng số 1"),
         ("orange", "PPR", "Đi trên đồ thị người dùng – sản phẩm – khía cạnh, chạm tới sản phẩm ít tương tác",
          f"β = {BETA} (λ = {LAM})"),
         ("green", "Khớp khía cạnh", "Sản phẩm được khen đúng khía cạnh bạn quan tâm", f"γ = {GAMMA} (k = {K})")]
    for col, (mau, ten, mo_ta, trong_so) in zip(st.columns(3), o, strict=True):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**:{mau}[{ten}]** · {trong_so}")
            st.caption(mo_ta)
    st.latex(r"\text{Điểm}(u,i) = z(S_{\text{LightGCN}}) + \beta\, z(S_{\text{PPR}}) + \gamma\, z(S_{\text{Aspect}})")


def chon_san_pham(item_id: str):
    st.session_state.chon_sp = (user, item_id)


def buoc_4_top10(top: pd.DataFrame) -> str:
    """Vẽ lưới thẻ; trả về sản phẩm đang chọn (mặc định hạng 1, đổi người dùng thì đặt lại)."""
    st.subheader("④ Top-10 sản phẩm")
    chon_user, chon = st.session_state.get("chon_sp") or (None, None)
    if chon_user != user or chon not in set(top.item_id):
        chon = top.item_id.iloc[0]
        st.session_state.chon_sp = (user, chon)
    for start in range(0, len(top), 5):
        for col, r in zip(st.columns(5), top.iloc[start:start + 5].itertuples(), strict=False):
            with col.container(border=True, height="stretch"):
                st.image(anh(r.image_url), width="stretch")
                st.markdown(f"**#{r.rank}** {nhan_nhom(r.group)}")
                st.markdown(md(short(r.title, 60)), help=md(r.title))
                st.markdown(f"Điểm **{r.score:+.2f}**")
                st.caption("  \n".join(f":{mau}[{COMPONENTS[c][0]} {round(getattr(r, c), 2) + 0.0:+.2f}]"
                                       for c, mau in COMP3.items() if pd.notna(getattr(r, c))))
                st.button("Vì sao gợi ý?", key=f"why_{r.item_id}", width="stretch", on_click=chon_san_pham,
                          args=(r.item_id,), type="primary" if r.item_id == chon else "secondary")
    with st.expander("So sánh đóng góp của 10 sản phẩm"):
        st.altair_chart(bieu_do_dong_gop(top), width="stretch")
    return chon


def bieu_do_dong_gop(top: pd.DataFrame):
    long = top.melt(id_vars=["rank", "title"], value_vars=[c for c in COMP3 if top[c].notna().any()],
                    var_name="col", value_name="v").dropna()
    long["Thành phần"] = long.col.map(lambda c: COMPONENTS[c][0])
    long["Sản phẩm"] = long["rank"].astype(str) + ". " + long.title.map(short)
    used = [COMPONENTS[c] for c in COMP3 if c in set(long.col)]
    order = (top["rank"].astype(str) + ". " + top.title.map(short)).tolist()
    bars = alt.Chart(long).mark_bar(cornerRadius=2).encode(
        x=alt.X("v:Q", title="Đóng góp vào điểm (trọng số × z-score)"),
        y=alt.Y("Sản phẩm:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
        color=alt.Color("Thành phần:N", scale=alt.Scale(domain=[u[0] for u in used], range=[u[1] for u in used]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Sản phẩm:N", "Thành phần:N", alt.Tooltip("v:Q", format="+.2f", title="Đóng góp")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888").encode(x="x:Q")
    return (bars + zero).properties(height=340)


def buoc_5_giai_thich(r):
    st.subheader("⑤ Explainability")
    w, s = UP.get(user, {}), IP.get(r.item_id, {})
    ex = explain(w, s, ITEM_Q.get(r.item_id, {}), USER_Q.get(user, {}))
    with st.container(border=True):
        trai, phai = st.columns([1, 2], gap="large")
        with trai:
            st.image(anh(r.image_url), width="stretch")
            st.markdown(f"**#{r.rank}. {md(r.title)}**")
            hang = f"Thương hiệu: {md(r.store)} · " if pd.notna(r.store) else ""
            st.caption(f"{hang}{r.n_train} lượt mua (train)")
            st.markdown(nhan_nhom(r.group))
        with phai:
            if ex.aspect is None:
                st.info(ex.text)
            else:
                st.markdown(f"### :green-badge[Khớp khía cạnh: {ASPECTS[ex.aspect]}]")
                c1, c2 = st.columns(2)
                c1.metric("Bạn quan tâm (w)", f"{w[ex.aspect]:.0%}")
                c2.metric("Người mua khen (s, từ −1 đến +1)", f"{s[ex.aspect]:+.2f}")
                st.info(f'"{md(ex.item_quote)}"', icon="💬")
                ngay = QUOTE_DATE[r.item_id][ex.aspect]
                st.caption(f"Trích review của người mua sản phẩm này, ngày {ngay:%d/%m/%Y}")
                if ex.user_quote:
                    st.caption(f'Bạn từng viết: "{md(ex.user_quote)}"')
            if s:
                st.altair_chart(bieu_do_cam_xuc(s, ex.aspect), width="stretch")


def bieu_do_cam_xuc(s: dict[str, float], khop: str | None):
    df = pd.DataFrame([{"Khía cạnh": ASPECTS[a], "s": s[a], "mau": "#00b894" if s[a] >= 0 else "#e5484d",
                        "dam": 1.0 if khop in (None, a) else 0.4} for a in ASPECT_KEYS if a in s])
    return alt.Chart(df).mark_bar(cornerRadius=2).encode(
        x=alt.X("s:Q", title="Cảm xúc của người mua (−1 chê, +1 khen)", scale=alt.Scale(domain=[-1, 1])),
        y=alt.Y("Khía cạnh:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=160)),
        color=alt.Color("mau:N", scale=None), opacity=alt.Opacity("dam:Q", scale=None),
        tooltip=[alt.Tooltip("Khía cạnh:N"), alt.Tooltip("s:Q", format="+.2f")],
    ).properties(height=alt.Step(24))


def trang_goi_y():
    buoc_1_nguoi_dung()
    buoc_2_so_thich()
    buoc_3_mo_hinh()
    top = rec_table("E", user)
    if top.empty:
        st.info("Không có gợi ý của E cho người dùng này.")
        return
    chon = buoc_4_top10(top)
    buoc_5_giai_thich(next(r for r in top.itertuples() if r.item_id == chon))


# ---------------------------------------------------------------- trang 2: so sánh
def trang_so_sanh():
    st.subheader(f"{cmp_model} ({schema.MODELS[cmp_model]})  so với  E ({schema.MODELS['E']})")
    a_tab, e_tab = rec_table(cmp_model, user), rec_table("E", user)
    c1, c2, c3 = st.columns(3)
    c1.metric(f"SP thưa trong top-10 của {cmp_model}", int((a_tab.group == "sparse").sum()))
    c2.metric("SP thưa trong top-10 của E", int((e_tab.group == "sparse").sum()))
    c3.metric("Số sản phẩm trùng", len(set(a_tab.item_id) & set(e_tab.item_id)))

    def styled(t: pd.DataFrame):
        view = t.assign(Ảnh=[anh(u, True) for u in t.image_url])[["rank", "Ảnh", "title", "Nhóm", "score"]]
        view = view.rename(columns={"rank": "#", "title": "Sản phẩm", "score": "Điểm"})
        return view.style.apply(
            lambda row: [f"background-color: {POS_BG}; color: {INK}" if row["Nhóm"] == "thưa" else ""] * len(row),
            axis=1).format({"Điểm": "{:+.2f}"})

    col_a, col_e = st.columns(2)
    col_a.markdown(f"**{cmp_model}**")
    col_a.dataframe(styled(a_tab), hide_index=True, width="stretch", column_config=CMP_COLS)
    col_e.markdown("**E**")
    col_e.dataframe(styled(e_tab), hide_index=True, width="stretch", column_config=CMP_COLS)
    st.caption("Dòng tô nền là sản phẩm thuộc nhóm thưa (1–5 tương tác train); cột Nhóm ghi rõ nhóm.")


# ---------------------------------------------------------------- trang 3: opinion mining trực tiếp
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


def trang_opinion_mining():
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


# ---------------------------------------------------------------- trang 4: bảng kết quả
def trang_ket_qua():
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


{PAGES[0]: trang_goi_y, PAGES[1]: trang_so_sanh, PAGES[2]: trang_opinion_mining, PAGES[3]: trang_ket_qua}[page]()
