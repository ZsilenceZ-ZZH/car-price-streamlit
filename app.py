# -*- coding: utf-8 -*-
"""
二手车智能评估与相似车推荐平台（Streamlit 单文件多页面）
作者：曾梓浩  学号：424470122
运行：streamlit run app.py
说明：数据与模型仅用于课程学习演示，价格为模型估计值，不构成交易依据。
"""
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    import importlib.util

    HAS_SHAP = importlib.util.find_spec("shap") is not None
except Exception:
    HAS_SHAP = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "cars_clean.csv")
MODEL = os.path.join(BASE, "outputs", "rf_model.pkl")
XCOLS = os.path.join(BASE, "outputs", "X_test.csv")

RMSE = 2339.14
R2_TEST = 0.9136
MAE_TEST = 1520.85

st.set_page_config(page_title="二手车智能评估平台", layout="wide", page_icon="🚗")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2.6rem; max-width: 1320px;}
h1, h2, h3 {letter-spacing: -0.4px;}
[data-testid="stMetric"] {
  background: linear-gradient(135deg, rgba(46,134,193,.11), rgba(22,160,133,.07));
  border: 1px solid rgba(46,134,193,.22);
  border-radius: 16px; padding: 14px 18px;
}
[data-testid="stMetricLabel"] p {font-size: .82rem; opacity: .72; letter-spacing: .3px;}
[data-testid="stMetricValue"] {font-size: 1.85rem; font-weight: 700;}
[data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden;}
hr {opacity: .15;}
</style>
""", unsafe_allow_html=True)

CAT_COLS = ["manufacturer", "condition", "fuel", "transmission", "drive", "region"]

COLORWAY = ["#2E86C1", "#16A085", "#E67E22", "#8E44AD",
            "#C0392B", "#2980B9", "#27AE60", "#F39C12"]

FEAT_CN = {"car_age": "车龄", "odometer": "行驶里程",
           "odo_per_year": "年均里程", "brand_tier": "品牌档次"}


def feat_cn(name):
    if name in FEAT_CN:
        return FEAT_CN[name]
    for pre, label in [("manufacturer_", "品牌="), ("condition_", "车况="),
                       ("fuel_", "燃料="), ("transmission_", "变速箱="),
                       ("drive_", "驱动="), ("region_", "地区=")]:
        if name.startswith(pre):
            return label + name[len(pre):]
    return name


def hero(title, sub):
    st.markdown(
        f"""
        <div style="padding:24px 28px;border-radius:20px;margin:0 0 18px 0;
                    background:linear-gradient(115deg,#0F3B57 0%,#1B6C86 52%,#22917F 100%);
                    box-shadow:0 12px 30px rgba(15,59,87,.22)">
          <div style="color:#fff;font-size:31px;font-weight:800;
                      letter-spacing:-.6px;line-height:1.2">{title}</div>
          <div style="color:rgba(255,255,255,.86);font-size:13.5px;
                      margin-top:6px;line-height:1.5">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _theme():
    try:
        t = st.context.theme.type
        if t in ("light", "dark"):
            return t
    except Exception:
        pass
    try:
        b = st.get_option("theme.base")
        if b in ("light", "dark"):
            return b
    except Exception:
        pass
    return "light"


TPL = "plotly_dark" if _theme() == "dark" else "plotly_white"


def style(fig, height=360, title=None, showlegend=False):
    fig.update_layout(
        template=TPL,
        height=height,
        colorway=COLORWAY,
        margin=dict(l=10, r=14, t=52 if title else 16, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        hoverlabel=dict(font_size=13, bordercolor="rgba(0,0,0,0)"),
        showlegend=showlegend,
        legend=dict(orientation="h", y=-0.22),
    )
    if title:
        fig.update_layout(title=dict(text=title, x=0.008, xanchor="left",
                                     font=dict(size=15)))
    return fig


def show(fig, height=360, title=None, showlegend=False):
    st.plotly_chart(
        style(fig, height, title, showlegend),
        width="stretch",
        config={"displayModeBar": False, "scrollZoom": False},
    )


@st.cache_data(show_spinner="正在加载车源数据…")
def load_data():
    df = pd.read_csv(DATA)
    df = df[~(df["flag_price_fishing"] | df["flag_price_extreme"])].reset_index(drop=True)
    return df


@st.cache_resource(show_spinner="正在加载估价模型…")
def load_model():
    return joblib.load(MODEL)


@st.cache_resource(show_spinner="正在构建相似车索引…")
def build_knn():
    df = load_data()
    cache = os.path.join(BASE, "outputs", "knn_X.npz")
    if os.path.exists(cache):
        try:
            z = np.load(cache, allow_pickle=True)
            if z["X"].shape[0] == len(df):
                X = z["X"]
                return NearestNeighbors(n_neighbors=6, metric="euclidean").fit(X), X
        except Exception:
            pass
    df_enc = pd.get_dummies(df, columns=CAT_COLS, drop_first=True)
    cat_dummy = [c for c in df_enc.columns if c.startswith(tuple(x + "_" for x in CAT_COLS))]
    feats = ["car_age", "odometer", "odo_per_year"] + cat_dummy
    X = StandardScaler().fit_transform(df_enc[feats].astype(float))
    nn = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(X)
    try:
        np.savez_compressed(cache, X=X)
    except Exception:
        pass
    return nn, X


def _go_search(brand, model):
    st.session_state["goto"] = "车源搜索"
    st.session_state["prefill"] = (brand, model)


@st.cache_data(show_spinner=False)
def xcols():
    return pd.read_csv(XCOLS, nrows=1).columns.tolist()


def build_input_row(df, manufacturer, condition, fuel, transmission, drive, region,
                    year, odometer):
    """构造一条与训练列完全对齐的输入样本（缺失列补 0，reindex 兜底）"""
    car_age = max(2024 - year, 0)
    row = {
        "car_age": car_age,
        "odometer": odometer,
        "odo_per_year": odometer / (car_age + 1),
        "manufacturer": manufacturer,
        "condition": condition,
        "fuel": fuel,
        "transmission": transmission,
        "drive": drive,
        "region": region,
    }
    one = pd.DataFrame([row])
    enc = pd.get_dummies(one, columns=CAT_COLS, drop_first=True)
    cols = xcols()
    brand_median = df.groupby("manufacturer")["price"].median().sort_values()
    order = brand_median.index.tolist()
    tier = {b: (0 if i < len(order) / 3 else (1 if i < 2 * len(order) / 3 else 2))
            for i, b in enumerate(order)}
    enc["brand_tier"] = tier.get(manufacturer, 1)
    return enc.reindex(columns=cols, fill_value=0).astype(float)


PALETTE = ["#2E86C1", "#8E44AD", "#16A085", "#D35400", "#C0392B",
           "#2C3E50", "#27AE60", "#F39C12", "#7F8C8D", "#2980B9"]


def brand_card_html(car):
    key = sum(ord(ch) for ch in str(car["manufacturer"]))
    color = PALETTE[key % len(PALETTE)]
    return f"""
    <div style="border-radius:16px;padding:18px 22px;color:#fff;
                background:linear-gradient(135deg,{color} 0%,{color}88 100%);
                box-shadow:0 6px 18px rgba(0,0,0,.12)">
      <div style="font-size:12px;letter-spacing:2px;opacity:.85">{str(car['manufacturer']).upper()}</div>
      <div style="font-size:26px;font-weight:700;margin:2px 0 6px">{car['model']}</div>
      <div style="font-size:13px;opacity:.92">{int(car['year'])} 年 · {int(car['car_age'])} 年车龄 ·
        {int(car['odometer']):,} mi · {car['condition']}</div>
      <div style="font-size:28px;font-weight:700;margin-top:10px">${car['price']:,.0f}</div>
    </div>
    """


@st.cache_resource(show_spinner=False)
def get_explainer():
    import shap

    model = pipe.named_steps["rf"] if hasattr(pipe, "named_steps") else pipe
    return shap.TreeExplainer(model)


@st.cache_data(show_spinner=False)
def shap_contrib(values: tuple):
    X = pd.DataFrame([list(values)], columns=xcols())
    Xs = pipe[:-1].transform(X) if hasattr(pipe, "named_steps") else X
    sv = get_explainer().shap_values(Xs)[0]
    base = float(np.ravel(get_explainer().expected_value)[0])
    return sv, base


def shap_waterfall(sv, base, pred):
    s = pd.Series(np.asarray(sv, dtype=float), index=xcols())
    top = s.abs().sort_values(ascending=False).head(5).index.tolist()
    rest = float(s.drop(index=top).sum())
    labels = (["基线（全体均值）"] + [feat_cn(f) for f in top]
              + [f"其余 {len(s) - len(top)} 项"] + ["模型估价"])
    vals = [float(s[f]) for f in top] + [rest]
    measures = ["absolute"] + ["relative"] * len(vals) + ["total"]
    xs = [base] + vals + [0]
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=measures, y=labels, x=xs,
        text=[f"${base:,.0f}"] + [f"{v:+,.0f}" for v in vals] + [f"${pred:,.0f}"],
        textposition="outside",
        connector=dict(line=dict(color="rgba(120,120,120,.4)")),
        increasing=dict(marker_color="#16A085"),
        decreasing=dict(marker_color="#C0392B"),
        totals=dict(marker_color="#2E86C1"),
        hovertemplate="%{y}<br>%{x:+,.0f} 美元<extra></extra>",
    ))
    fig.update_xaxes(title="价格（美元）")
    return fig


# ---------------------------------------------------------------- 首页
def page_home(df):
    hero("二手车市场总览",
         f"{len(df):,} 条有效车源 · 随机森林定价 · SHAP 归因 · KNN 相似车检索　|　"
         "数据来源为 Craigslist 教学化改编数据，仅供学习演示")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("有效车源", f"{len(df):,}")
    c2.metric("价格中位数", f"${df['price'].median():,.0f}")
    c3.metric("平均车龄", f"{df['car_age'].mean():.1f} 年")
    c4.metric("覆盖品牌", f"{df['manufacturer'].nunique()} 个")

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(go.Histogram(
            x=df["price"], nbinsx=60,
            marker=dict(color="#2E86C1", line=dict(width=0)),
        ))
        fig.update_traces(hovertemplate="价格区间 $%{x:,.0f}<br>车源 %{y} 台<extra></extra>")
        fig.update_xaxes(title="价格（美元）", range=[0, 35000])
        fig.update_yaxes(title="车源数", gridcolor="rgba(130,130,130,.12)")
        show(fig, 340, "价格分布（可缩放、悬停看数量）")

    with col2:
        g = (df.groupby("manufacturer")
               .agg(n=("id", "size"), med=("price", "median"))
               .sort_values("n", ascending=True).tail(8))
        fig = go.Figure(go.Bar(
            y=g.index, x=g["n"], orientation="h",
            marker=dict(color=g["n"], colorscale="Teal", showscale=False),
            customdata=g["med"],
            hovertemplate="%{y}<br>车源 %{x} 台<br>中位价 $%{customdata:,.0f}<extra></extra>",
        ))
        fig.update_xaxes(title="车源数")
        show(fig, 340, "车源数量 Top8 品牌")

    g = (df.groupby("car_age").agg(med=("price", "median"), n=("id", "size")).reset_index())
    g = g[g["n"] >= 30]
    fig = go.Figure(go.Scatter(
        x=g["car_age"], y=g["med"], mode="lines+markers", customdata=g["n"],
        line=dict(color="#E67E22", width=2.6, shape="spline"),
        marker=dict(size=6, color="#E67E22"),
        fill="tozeroy", fillcolor="rgba(230,126,34,.12)",
        hovertemplate="车龄 %{x} 年<br>中位价 $%{y:,.0f}<br>样本 %{customdata} 台<extra></extra>",
    ))
    fig.update_xaxes(title="车龄（年）")
    fig.update_yaxes(title="价格中位数（美元）", gridcolor="rgba(130,130,130,.12)")
    show(fig, 380, "价格随车龄衰减（悬停看样本量）")

    st.caption("三张图均支持拖拽缩放、悬停查看精确数值；双击图内可复位。")


# ---------------------------------------------------------------- 车源搜索
def page_search(df):
    hero("车源搜索", "关键词 / 品牌 / 车况 / 价格区间四维筛选，结果可排序、可导出")

    pre = st.session_state.pop("prefill", None)
    if pre:
        st.session_state["search_brand"] = pre[0]
        st.session_state["search_kw"] = pre[1]

    kw = st.text_input("关键词（品牌 / 型号 / 车况 / 燃料）", key="search_kw")
    col1, col2, col3 = st.columns(3)
    brands = ["全部"] + sorted(df["manufacturer"].unique().tolist())
    brand = col1.selectbox("品牌", brands, key="search_brand")
    conds = ["全部"] + sorted(df["condition"].dropna().unique().tolist())
    cond = col2.selectbox("车况", conds)
    price_range = col3.slider("价格区间（美元）", 500, int(df["price"].quantile(0.99)),
                              (1500, int(df["price"].quantile(0.9))))

    view = df[(df["price"] >= price_range[0]) & (df["price"] <= price_range[1])]
    if brand != "全部":
        view = view[view["manufacturer"] == brand]
    if cond != "全部":
        view = view[view["condition"] == cond]
    if kw:
        mask = (view["manufacturer"].str.contains(kw, case=False, na=False)
                | view["model"].str.contains(kw, case=False, na=False)
                | view["condition"].str.contains(kw, case=False, na=False)
                | view["fuel"].str.contains(kw, case=False, na=False))
        view = view[mask]

    view = view.reset_index(drop=True)
    view.insert(0, "序号", np.arange(1, len(view) + 1))

    m1, m2, m3 = st.columns(3)
    m1.metric("命中车源", f"{len(view):,} 台")
    m2.metric("其中位价", f"${view['price'].median():,.0f}" if len(view) else "—")
    m3.metric("平均车龄", f"{view['car_age'].mean():.1f} 年" if len(view) else "—")

    if len(view):
        fig = go.Figure(go.Histogram(x=view["price"], nbinsx=50, marker_color="#5DADE2"))
        fig.update_traces(hovertemplate="价格 $%{x:,.0f}<br>车源 %{y} 台<extra></extra>")
        fig.update_xaxes(title="价格（美元）")
        fig.update_yaxes(title="车源数")
        show(fig, 260, "当前筛选结果的价格分布")

    show_cols = ["序号", "id", "manufacturer", "model", "year", "car_age",
                 "condition", "fuel", "odometer", "price", "region"]
    st.dataframe(
        view[show_cols].rename(columns={
            "id": "编号", "manufacturer": "品牌", "model": "型号", "year": "年份",
            "car_age": "车龄(年)", "condition": "车况", "fuel": "燃料",
            "odometer": "里程(mi)", "price": "价格($)", "region": "地区",
        }),
        hide_index=True, width="stretch", height=440,
        column_config={
            "年份": st.column_config.NumberColumn(format="%d"),
            "车龄(年)": st.column_config.NumberColumn(format="%d"),
            "里程(mi)": st.column_config.NumberColumn(format="%d"),
            "价格($)": st.column_config.NumberColumn(format="$%d"),
        },
    )
    st.caption(f"共 {len(view):,} 条，表格支持点击表头排序；序号按当前筛选结果从 1 连续排列。")

    if len(view):
        csv = view.drop(columns=["序号"]).to_csv(index=False).encode("utf-8-sig")
        st.download_button("下载当前筛选结果（CSV）", csv,
                           file_name="cars_filtered.csv", mime="text/csv")


# ---------------------------------------------------------------- 车辆详情
def page_detail(df):
    hero("车辆详情", "单车属性、品牌内价格定位、同品牌同年份段对比与全市场分位")

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    car_id = c1.selectbox("选择车辆编号", df["id"].tolist())
    car = df[df["id"] == car_id].iloc[0]
    if c2.button("同款在售 →", width="stretch",
                 on_click=_go_search,
                 args=(str(car["manufacturer"]), str(car["model"]))):
        pass
    st.markdown(brand_card_html(car), unsafe_allow_html=True)
    st.caption("原始数据中的 image_url 为 img.example.com 占位地址，无真实车辆照片，故以品牌视觉卡片呈现。")

    left, right = st.columns([1, 1.25])
    with left:
        info = pd.DataFrame({
            "属性": ["车辆编号", "品牌", "型号", "出厂年份", "车龄", "挂牌价格",
                     "行驶里程", "年均里程", "车况", "燃料", "变速箱", "驱动方式",
                     "挂牌地区", "log 价格"],
            "数值": [
                str(int(car["id"])), str(car["manufacturer"]), str(car["model"]),
                f"{int(car['year'])} 年", f"{int(car['car_age'])} 年",
                f"${car['price']:,.0f}", f"{int(car['odometer']):,} mi",
                f"{int(car['odo_per_year']):,} mi/年", str(car["condition"]),
                str(car["fuel"]), str(car["transmission"]), str(car["drive"]),
                str(car["region"]), f"{car['log_price']:.3f}",
            ],
        })
        st.dataframe(info, hide_index=True, width="stretch", height=560)

    with right:
        sub = df[df["manufacturer"] == car["manufacturer"]]
        fig = go.Figure()
        fig.add_trace(go.Scattergl(
            x=sub["car_age"], y=sub["price"], mode="markers", name="同品牌车源",
            marker=dict(size=6, color="#5DADE2", opacity=0.35),
            hovertemplate="车龄 %{x} 年<br>价格 $%{y:,.0f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[car["car_age"]], y=[car["price"]], mode="markers+text", name="本车",
            marker=dict(size=20, color="#E74C3C", symbol="star"),
            text=["本车"], textposition="top center",
            hovertemplate="本车<br>车龄 %{x} 年<br>价格 $%{y:,.0f}<extra></extra>",
        ))
        fig.update_xaxes(title="车龄（年）")
        fig.update_yaxes(title="价格（美元）")
        show(fig, 300, f"{car['manufacturer']} 品牌内价格定位", showlegend=True)

        same = df[(df["manufacturer"] == car["manufacturer"])
                  & (df["car_age"].between(car["car_age"] - 2, car["car_age"] + 2))]
        if len(same) >= 5:
            peer_med = same["price"].median()
            delta = car["price"] / peer_med - 1
            st.metric("同品牌同年份段中位价", f"${peer_med:,.0f}",
                      f"本车 {delta:+.1%}", delta_color="inverse")
            st.caption(f"对比样本：{len(same)} 台同品牌、车龄 {int(car['car_age']) - 2}—"
                       f"{int(car['car_age']) + 2} 年的车源。")
        else:
            st.caption("同组样本不足 5 台，未给出中位价对比。")

    pct = float((df["price"] < car["price"]).mean())
    st.progress(min(max(pct, 0.0), 1.0), text=f"价格处于全体车源的第 {pct:.0%} 分位")
    st.caption("提示：manufacturer 与 model 在教学化数据中为独立随机配对，model 不代表真实车系归属。")


# ---------------------------------------------------------------- 智能估价
def page_estimate(df, pipe):
    hero("智能估价", "8 项属性 → 随机森林参考价 + 误差区间 + SHAP 单样本归因")
    st.caption(f"模型：随机森林（400 棵、深度 8、最小分裂 20），测试集 R²={R2_TEST:.4f}、"
               f"MAE=${MAE_TEST:,.0f}。")

    if "est_history" not in st.session_state:
        st.session_state["est_history"] = []

    def render_history():
        hist = st.session_state.get("est_history", [])
        if not hist:
            return
        st.subheader(f"本次会话估价记录（{len(hist)} 条）")
        hdf = pd.DataFrame(hist)
        st.dataframe(hdf, hide_index=True, width="stretch", height=230)
        c_a, c_b = st.columns([1, 1])
        c_a.download_button("导出估价记录（CSV）",
                            hdf.to_csv(index=False).encode("utf-8-sig"),
                            file_name="估价记录.csv", mime="text/csv")
        if c_b.button("清空记录"):
            st.session_state["est_history"] = []
            st.rerun()

    with st.form("estimate"):
        c1, c2, c3 = st.columns(3)
        brand = c1.selectbox("品牌", sorted(df["manufacturer"].unique().tolist()))
        year = c2.slider("出厂年份", 1995, 2024, 2018)
        odo = c3.number_input("行驶里程（英里）", min_value=500, max_value=400000,
                              value=80000, step=5000)
        c4, c5, c6 = st.columns(3)
        cond = c4.selectbox("车况", sorted(df["condition"].dropna().unique().tolist()))
        fuel = c5.selectbox("燃料", sorted(df["fuel"].unique().tolist()))
        trans = c6.selectbox("变速箱", sorted(df["transmission"].dropna().unique().tolist()))
        c7, c8 = st.columns(2)
        drive = c7.selectbox("驱动方式", sorted(df["drive"].dropna().unique().tolist()))
        region = c8.selectbox("挂牌地区", sorted(df["region"].unique().tolist()))
        submitted = st.form_submit_button("开始估价")

    if not submitted:
        st.info("填写上方 8 项属性后点击「开始估价」，结果会显示估价区间、关键因素敏感性与同类车对比。")
        render_history()
        return

    X_new = build_input_row(df, brand, cond, fuel, trans, drive, region, year, odo)
    pred = float(pipe.predict(X_new)[0])
    lo, hi = max(pred - RMSE, 0), pred + RMSE

    st.markdown(
        f"""
        <div style="padding:18px 22px;border-radius:12px;background:rgba(39,174,96,.12);
                    border:1px solid rgba(39,174,96,.45)">
          <div style="font-size:13px;opacity:.75">参考估价</div>
          <div style="font-size:40px;font-weight:700;line-height:1.2">${pred:,.0f}</div>
          <div style="font-size:13px;opacity:.8">误差区间（±1 个测试集 RMSE）：${lo:,.0f} — ${hi:,.0f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    car_age = max(2024 - year, 0)
    peer = df[(df["manufacturer"] == brand) & (df["car_age"].between(car_age - 2, car_age + 2))]
    peer_med = float(peer["price"].median()) if len(peer) else None

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[pred], y=["估价"], mode="markers", name="模型估价",
        marker=dict(size=16, color="#27AE60"),
        error_x=dict(type="data", array=[hi - pred], arrayminus=[pred - lo],
                     thickness=7, width=14, color="#27AE60"),
        hovertemplate="预测 $%{x:,.0f}<extra></extra>",
    ))
    if peer_med:
        fig.add_vline(x=peer_med, line_dash="dash", line_color="#E67E22",
                      annotation_text=f"同类中位 ${peer_med:,.0f}",
                      annotation_position="top")
    xmin = max(0, min([lo] + ([peer_med] if peer_med else [])) * 0.85)
    xmax = max([hi] + ([peer_med] if peer_med else [])) * 1.15
    fig.update_xaxes(title="价格（美元）", range=[xmin, xmax])
    fig.update_yaxes(showticklabels=False)
    show(fig, 240, "估价与参考区间")

    if HAS_SHAP:
        sv, base = shap_contrib(tuple(float(v) for v in X_new.iloc[0].tolist()))
        show(shap_waterfall(sv, base, pred), 420,
             "SHAP 归因：这台车的估价是怎么拆出来的")
        st.caption(f"基线是训练集平均估价 ${base:,.0f}；红色拉低价格、绿色抬高价格，"
                   "各项贡献之和与模型输出严格相等。")
    else:
        st.info("当前环境未安装 shap，单样本归因不可用。")

    st.session_state["est_history"].append({
        "时间": datetime.now().strftime("%H:%M:%S"),
        "品牌": brand, "出厂年份": year, "里程(mi)": int(odo),
        "车况": cond, "燃料": fuel, "变速箱": trans, "驱动": drive,
        "地区": region, "估价($)": round(pred),
        "区间下限($)": round(lo), "区间上限($)": round(hi),
        "同类中位($)": round(peer_med) if peer_med else None,
    })

    def predict_with(**over):
        kw = dict(manufacturer=brand, condition=cond, fuel=fuel, transmission=trans,
                  drive=drive, region=region, year=year, odometer=odo)
        kw.update(over)
        return float(pipe.predict(build_input_row(df, **kw))[0])

    cases = [
        ("车龄 -1 年", predict_with(year=year + 1)),
        ("车龄 +1 年", predict_with(year=year - 1)),
        ("里程 -1 万英里", predict_with(odometer=max(odo - 10000, 500))),
        ("里程 +1 万英里", predict_with(odometer=odo + 10000)),
    ]
    labels = [c[0] for c in cases]
    deltas = [c[1] - pred for c in cases]
    fig = go.Figure(go.Bar(
        x=deltas, y=labels, orientation="h",
        marker_color=["#2ECC71" if d >= 0 else "#E74C3C" for d in deltas],
        text=[f"{d:+,.0f}" for d in deltas], textposition="outside",
        hovertemplate="%{y}<br>价格变化 %{x:+,.0f} 美元<extra></extra>",
    ))
    fig.update_xaxes(title="相对基准估价的变化（美元）")
    show(fig, 280, "关键因素敏感性（单变量扰动）")

    c_left, c_right = st.columns(2)
    if peer_med:
        gap = pred / peer_med - 1
        c_left.metric("同品牌同年份段中位价", f"${peer_med:,.0f}", f"估价 {gap:+.1%}",
                      delta_color="off")
        c_right.metric("对比样本量", f"{len(peer):,} 台")
        if abs(gap) > 0.3:
            st.warning("估价与同类车中位价相差超过 30%，该属性组合在样本中较少，建议结合实车车况复核。")
    st.caption("敏感性分析：固定其他 7 项，仅改变一个变量后重新预测，差值即该因素对本次估价的影响。")
    st.caption("说明：估价为模型统计推断结果，未考虑车况实拍、事故记录与地区供需，不构成交易依据。")
    render_history()


# ---------------------------------------------------------------- 多车对比
def _score(s, invert=False):
    lo, hi = float(s.min()), float(s.max())
    if hi == lo:
        return pd.Series([1.0] * len(s), index=s.index)
    z = (s - lo) / (hi - lo)
    return 1 - z if invert else z


def page_compare(df, pipe):
    hero("多车对比", "2—3 台并排比较属性、价格，并给出模型估价与挂牌偏差")

    ids = df["id"].tolist()
    c1, c2, c3 = st.columns(3)
    id_a = c1.selectbox("车辆 A", ids, index=0)
    id_b = c2.selectbox("车辆 B", ids, index=1)
    id_c = c3.selectbox("车辆 C（可选）", [None] + ids, index=0,
                        format_func=lambda x: "不选" if x is None else str(int(x)))

    picked = [x for x in (id_a, id_b, id_c) if x is not None]
    picked = list(dict.fromkeys(picked))
    if len(picked) < 2:
        st.info("车辆 A 与车辆 B 不能是同一台，请更换其中一台。")
        return

    cars = df[df["id"].isin(picked)].copy()
    cars["__o"] = cars["id"].apply(lambda x: picked.index(x))
    cars = cars.sort_values("__o").reset_index(drop=True)

    preds, devs = [], []
    for _, car in cars.iterrows():
        X = build_input_row(df, car["manufacturer"], car["condition"], car["fuel"],
                            car["transmission"], car["drive"], car["region"],
                            int(car["year"]), int(car["odometer"]))
        p = float(pipe.predict(X)[0])
        preds.append(p)
        devs.append(float(car["price"]) / p - 1)
    cars["pred"] = preds
    cars["dev"] = devs

    cols = st.columns(len(cars))
    for c, (_, car) in zip(cols, cars.iterrows()):
        with c:
            st.markdown(brand_card_html(car), unsafe_allow_html=True)

    st.subheader("属性对比")
    attrs = [
        ("品牌", "manufacturer", lambda v: str(v)),
        ("型号", "model", lambda v: str(v)),
        ("出厂年份", "year", lambda v: f"{int(v)}"),
        ("车龄（年）", "car_age", lambda v: f"{int(v)}"),
        ("挂牌价（$）", "price", lambda v: f"${v:,.0f}"),
        ("模型估价（$）", "pred", lambda v: f"${v:,.0f}"),
        ("挂牌 vs 估价", "dev", lambda v: f"{v:+.1%}"),
        ("里程（mi）", "odometer", lambda v: f"{int(v):,}"),
        ("年均里程（mi）", "odo_per_year", lambda v: f"{int(v):,}"),
        ("车况", "condition", lambda v: str(v)),
        ("燃料", "fuel", lambda v: str(v)),
        ("变速箱", "transmission", lambda v: str(v)),
        ("驱动", "drive", lambda v: str(v)),
        ("地区", "region", lambda v: str(v)),
    ]
    table = {"属性": [a[0] for a in attrs]}
    for i, (_, car) in enumerate(cars.iterrows(), start=1):
        table[f"车辆 {i}"] = [fmt(car[col]) for _, col, fmt in attrs]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")

    st.subheader("价格与综合评分")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(
            x=[f"{r['manufacturer']} / {r['model']}" for _, r in cars.iterrows()],
            y=cars["price"], marker_color=PALETTE[: len(cars)],
            text=[f"${v:,.0f}" for v in cars["price"]], textposition="outside",
            hovertemplate="%{x}<br>价格 $%{y:,.0f}<extra></extra>",
        ))
        fig.update_xaxes(tickangle=-15)
        fig.update_yaxes(title="挂牌价（美元）")
        show(fig, 330, "挂牌价对比")

    with right:
        cond_map = {"new": 1.0, "excellent": 0.95, "like new": 0.85,
                    "good": 0.7, "fair": 0.5, "salvage": 0.3}
        dims = ["价格优势", "车龄", "里程", "年均里程", "车况"]
        scores = pd.DataFrame({
            "价格优势": _score(cars["price"], invert=True),
            "车龄": _score(cars["car_age"], invert=True),
            "里程": _score(cars["odometer"], invert=True),
            "年均里程": _score(cars["odo_per_year"], invert=True),
            "车况": cars["condition"].map(cond_map).fillna(0.6),
        })
        fig = go.Figure()
        for i, (_, car) in enumerate(cars.iterrows()):
            vals = scores.iloc[i].tolist()
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=dims + [dims[0]], fill="toself",
                name=f"{car['manufacturer']} / {car['model']}",
                hovertemplate="%{theta}：%{r:.2f}<extra></extra>",
            ))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], visible=True)))
        show(fig, 330, "综合表现（0—1，越高越好）", showlegend=True)

    fig = go.Figure(go.Bar(
        x=cars["dev"] * 100,
        y=[f"{r['manufacturer']} / {r['model']}" for _, r in cars.iterrows()],
        orientation="h",
        marker=dict(color=["#C0392B" if d > 0 else "#16A085" for d in cars["dev"]]),
        text=[f"{d:+.1%}" for d in cars["dev"]], textposition="outside",
        hovertemplate="%{y}<br>挂牌价相对模型估价 %{x:+.1f}%<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="rgba(120,120,120,.55)", line_width=1)
    fig.update_xaxes(title="挂牌价相对模型估价的偏差（%）")
    show(fig, 250, "估价偏差：红=挂牌偏高，绿=挂牌偏低")

    hi = cars.loc[cars["dev"].idxmax()]
    lo = cars.loc[cars["dev"].idxmin()]
    hi_txt = (f"**{hi['manufacturer']} / {hi['model']}**"
              f"（{hi['dev']:+.1%}，挂牌 ${hi['price']:,.0f} vs 模型 ${hi['pred']:,.0f}）")
    lo_txt = (f"**{lo['manufacturer']} / {lo['model']}**"
              f"（{lo['dev']:+.1%}，挂牌 ${lo['price']:,.0f} vs 模型 ${lo['pred']:,.0f}）")
    if float(lo["dev"]) > 0:
        st.markdown(f"- {len(cars)} 台挂牌价均高于模型估价：{hi_txt} 溢价最大，{lo_txt} 溢价最小。")
    elif float(hi["dev"]) < 0:
        st.markdown(f"- {len(cars)} 台挂牌价均低于模型估价：{hi_txt} 折价最小，{lo_txt} 折价最大。")
    else:
        st.markdown(f"- 挂牌溢价最大：{hi_txt}\n- 挂牌折价最大：{lo_txt}")

    cheap = cars.loc[cars["price"].idxmin()]
    newest = cars.loc[cars["car_age"].idxmin()]
    low_odo = cars.loc[cars["odometer"].idxmin()]
    st.markdown(
        f"- 最低价：**{cheap['manufacturer']} / {cheap['model']}**（${cheap['price']:,.0f}）\n"
        f"- 车龄最小：**{newest['manufacturer']} / {newest['model']}**（{int(newest['car_age'])} 年）\n"
        f"- 里程最低：**{low_odo['manufacturer']} / {low_odo['model']}**（{int(low_odo['odometer']):,} mi）"
    )
    st.caption("综合评分把价格、车龄、里程、年均里程、车况分别归一化到 0—1；"
               "价格与里程越低、车龄越小得分越高，仅用于横向比较。")


# ---------------------------------------------------------------- 相似车推荐
def page_knn(df, knn_model, knn_X):
    hero("相似车推荐（KNN）", "30 维标准化特征上的欧氏距离 Top-5，已剔除查询车辆自身")
    car_id = st.selectbox("选择一台查询车辆", df["id"].tolist())
    q_idx = int(df.index[df["id"] == car_id][0])
    dist, ind = knn_model.kneighbors(knn_X[[q_idx]])
    neighbors = [int(i) for i in ind[0] if int(i) != q_idx][:5]
    sims = [1 / (1 + d) for d, i in zip(dist[0], ind[0]) if int(i) != q_idx][:5]

    q = df.loc[q_idx]
    st.markdown(f"**查询车辆：{q['manufacturer']} / {q['model']}**，{int(q['year'])} 年，"
                f"{int(q['odometer']):,} 英里，挂牌价 ${q['price']:,.0f}")

    rows = []
    for r, (i, s) in enumerate(zip(neighbors, sims), start=1):
        n = df.loc[i]
        rows.append({
            "序号": r, "编号": int(n["id"]),
            "车型": f"{n['manufacturer']} / {n['model']}",
            "年份": int(n["year"]), "车龄": int(n["car_age"]),
            "里程(mi)": int(n["odometer"]), "价格($)": int(n["price"]),
            "相似度": round(float(s), 3),
        })
    rec = pd.DataFrame(rows)

    st.dataframe(
        rec[["序号", "编号", "车型", "年份", "车龄", "里程(mi)", "价格($)", "相似度"]],
        hide_index=True, width="stretch", height=240,
        column_config={
            "年份": st.column_config.NumberColumn(format="%d"),
            "车龄": st.column_config.NumberColumn(format="%d"),
            "里程(mi)": st.column_config.NumberColumn(format="%d"),
            "价格($)": st.column_config.NumberColumn(format="$%d"),
            "相似度": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="%.3f"),
        },
    )

    col1, col2 = st.columns([1.15, 1])
    with col1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=rec["里程(mi)"], y=rec["价格($)"], mode="markers+text", name="推荐车",
            marker=dict(size=17, color=rec["相似度"], colorscale="Viridis",
                        cmin=min(sims), cmax=max(sims), showscale=True,
                        colorbar=dict(title="相似度", thickness=12, len=0.75)),
            text=[f"#{i}" for i in rec["序号"]], textposition="top center",
            customdata=np.stack([rec["车型"], rec["年份"], rec["相似度"]], axis=-1),
            hovertemplate="%{customdata[0]}<br>%{customdata[1]} 年<br>"
                          "%{x:,} mi<br>$%{y:,.0f}<br>相似度 %{customdata[2]:.3f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=[q["odometer"]], y=[q["price"]], mode="markers+text", name="查询车",
            marker=dict(size=22, color="#E74C3C", symbol="star"),
            text=["查询车"], textposition="top center",
            hovertemplate="查询车<br>%{x:,} mi<br>$%{y:,.0f}<extra></extra>",
        ))
        fig.update_xaxes(title="里程（英里）")
        fig.update_yaxes(title="价格（美元）")
        show(fig, 400, "价格—里程分布（悬停看车型与相似度）", showlegend=True)

    with col2:
        fig = go.Figure(go.Bar(
            x=sims, y=[f"#{i}" for i in rec["序号"]], orientation="h",
            marker=dict(color=sims, colorscale="Viridis"),
            text=[f"{s:.3f}" for s in sims], textposition="outside",
            hovertemplate="%{y}<br>相似度 %{x:.3f}<extra></extra>",
        ))
        fig.update_xaxes(title="相似度 1/(1+距离)", range=[0, max(sims) * 1.25])
        show(fig, 400, "Top-5 相似度")

    par = pd.DataFrame({
        "车辆": ["查询车"] + [f"#{i}" for i in rec["序号"]],
        "车龄": [int(q["car_age"])] + rec["车龄"].tolist(),
        "里程": [int(q["odometer"])] + rec["里程(mi)"].tolist(),
        "年均里程": [int(q["odo_per_year"])]
                    + [int(df.loc[i, "odo_per_year"]) for i in neighbors],
        "价格": [int(q["price"])] + rec["价格($)"].tolist(),
        "相似度": [1.0] + sims,
    })
    fig = px.parallel_coordinates(
        par, dimensions=["车龄", "里程", "年均里程", "价格"],
        color="相似度", color_continuous_scale="Viridis",
    )
    show(fig, 340, "多维特征对比（平行坐标，悬停看每台车的取值）")

    st.caption("推荐基于车龄、里程、年均里程与品牌/车况/燃料/变速箱/驱动/地区独热特征的欧氏距离，"
               "已剔除查询车辆自身；距离越小越相似。")


# ---------------------------------------------------------------- 主流程
df = load_data()
pipe = load_model()
knn_model, knn_X = build_knn()

st.sidebar.title("🚗 二手车智能平台")
st.sidebar.caption("曾梓浩 · 424470122")
PAGES = ["首页总览", "车源搜索", "车辆详情", "多车对比", "智能估价", "相似车推荐"]
if "goto" in st.session_state:
    _idx = PAGES.index(st.session_state.pop("goto"))
else:
    _idx = st.session_state.get("last_page_idx", 0)
page = st.sidebar.radio("功能导航", PAGES, index=_idx)
st.session_state["last_page_idx"] = PAGES.index(page)
st.sidebar.divider()
st.sidebar.caption(f"样本 {len(df):,} 条 · 30 维特征\n\n"
                   f"随机森林 400 棵 / 深度 8\n\n"
                   f"测试 R² {R2_TEST:.4f} · MAE ${MAE_TEST:,.0f}")
st.sidebar.caption("数据仅供学习演示，不构成交易依据。")

if page == "首页总览":
    page_home(df)
elif page == "车源搜索":
    page_search(df)
elif page == "车辆详情":
    page_detail(df)
elif page == "多车对比":
    page_compare(df, pipe)
elif page == "智能估价":
    page_estimate(df, pipe)
elif page == "相似车推荐":
    page_knn(df, knn_model, knn_X)
