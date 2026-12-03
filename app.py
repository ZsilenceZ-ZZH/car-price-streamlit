# -*- coding: utf-8 -*-
"""
二手车智能评估与相似车推荐平台（Streamlit 单文件多页面）
作者：曾梓浩  学号：424470122
运行：streamlit run app.py
说明：数据与模型仅用于课程学习演示，价格为模型估计值，不构成交易依据。
"""
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "cars_clean.csv")
MODEL = os.path.join(BASE, "outputs", "rf_model.pkl")
XCOLS = os.path.join(BASE, "outputs", "X_test.csv")

st.set_page_config(page_title="二手车智能评估平台", layout="wide", page_icon="🚗")

CAT_COLS = ["manufacturer", "condition", "fuel", "transmission", "drive", "region"]


@st.cache_data(show_spinner="正在加载车源数据…")
def load_data():
    df = pd.read_csv(DATA)
    df = df[~(df["flag_price_fishing"] | df["flag_price_extreme"])].reset_index(drop=True)
    return df


@st.cache_resource(show_spinner="正在加载估价模型…")
def load_model():
    return joblib.load(MODEL)


@st.cache_data(show_spinner=False)
def build_knn(df):
    df_enc = pd.get_dummies(df, columns=CAT_COLS, drop_first=True)
    cat_dummy = [c for c in df_enc.columns if c.startswith(tuple(x + "_" for x in CAT_COLS))]
    feats = ["car_age", "odometer", "odo_per_year"] + cat_dummy
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_enc[feats].astype(float))
    nn = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(X_scaled)
    return df_enc, feats, scaler, nn, X_scaled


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
    cols = pd.read_csv(XCOLS, nrows=1).columns.tolist()
    # 品牌档次：与训练脚本保持一致的静态映射（示例值，实际部署应持久化映射表）
    brand_median = df.groupby("manufacturer")["price"].median().sort_values()
    order = brand_median.index.tolist()
    tier = {b: (0 if i < len(order) / 3 else (1 if i < 2 * len(order) / 3 else 2))
            for i, b in enumerate(order)}
    enc["brand_tier"] = tier.get(manufacturer, 1)
    return enc.reindex(columns=cols, fill_value=0).astype(float)


df = load_data()
pipe = load_model()
df_enc, KNN_FEATS, knn_scaler, knn_model, knn_X = build_knn(df)

st.sidebar.title("🚗 二手车智能平台")
st.sidebar.caption("曾梓浩 · 424470122\n数据仅供学习演示")
page = st.sidebar.radio("功能导航", ["首页总览", "车源搜索", "车辆详情", "智能估价", "相似车推荐"])

if page == "首页总览":
    st.title("二手车市场总览")
    st.info("数据来源：Craigslist 二手车挂牌教学化改编数据；价格为模型估计，仅供学习演示，不构成交易依据。")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("有效车源", f"{len(df):,}")
    c2.metric("价格中位数", f"${df['price'].median():,.0f}")
    c3.metric("平均车龄", f"{df['car_age'].mean():.1f} 年")
    c4.metric("覆盖品牌", f"{df['manufacturer'].nunique()} 个")

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.hist(df["price"], bins=50, color="#5dade2")
        ax.set_title("价格分布（美元）")
        ax.set_xlabel("价格")
        ax.set_ylabel("车源数")
        st.pyplot(fig)
    with col2:
        top = df["manufacturer"].value_counts().head(8)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.bar(top.index, top.values, color="#48c9b0")
        ax.set_title("车源数量 Top8 品牌")
        ax.tick_params(axis="x", rotation=20)
        st.pyplot(fig)

    st.subheader("价格随车龄衰减")
    age_stat = df.groupby("car_age")["price"].agg(["median", "count"]).reset_index()
    age_stat = age_stat[age_stat["count"] >= 30]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(age_stat["car_age"], age_stat["median"], marker="o", color="#e67e22")
    ax.set_xlabel("车龄（年）")
    ax.set_ylabel("价格中位数（美元）")
    ax.grid(alpha=0.3)
    st.pyplot(fig)

elif page == "车源搜索":
    st.title("车源搜索")
    kw = st.text_input("关键词（品牌 / 型号 / 车况 / 燃料）", "")
    col1, col2, col3 = st.columns(3)
    brands = ["全部"] + sorted(df["manufacturer"].unique().tolist())
    brand = col1.selectbox("品牌", brands)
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
    st.caption(f"命中 {len(view):,} 条车源")
    st.dataframe(
        view[["id", "manufacturer", "model", "year", "condition", "fuel", "odometer", "price"]]
        .rename(columns={"manufacturer": "品牌", "model": "型号", "year": "年份",
                         "condition": "车况", "fuel": "燃料", "odometer": "里程(mi)", "price": "价格($)"})
        .head(200),
        use_container_width=True, height=420,
    )

elif page == "车辆详情":
    st.title("车辆详情")
    car_id = st.selectbox("选择车辆编号", df["id"].tolist())
    car = df[df["id"] == car_id].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("品牌 / 型号", f"{car['manufacturer']} / {car['model']}")
    c2.metric("年份 / 车龄", f"{int(car['year'])} / {int(car['car_age'])} 年")
    c3.metric("挂牌价格", f"${car['price']:,.0f}")
    st.write({
        "地区": car["region"], "车况": car["condition"], "燃料": car["fuel"],
        "变速箱": car["transmission"], "驱动": car["drive"],
        "里程(英里)": int(car["odometer"]), "年均里程(英里)": int(car["odo_per_year"]),
    })
    st.caption("提示：manufacturer 与 model 在教学化数据中为独立随机配对，model 不代表真实车系归属。")

elif page == "智能估价":
    st.title("智能估价")
    st.caption("输入车辆属性，模型将给出参考价格区间（模型为随机森林，测试集 R²≈0.90）。")
    with st.form("estimate"):
        c1, c2, c3 = st.columns(3)
        brand = c1.selectbox("品牌", sorted(df["manufacturer"].unique().tolist()))
        year = c2.slider("出厂年份", 1995, 2024, 2018)
        odo = c3.number_input("行驶里程（英里）", min_value=500, max_value=400000, value=80000, step=5000)
        c4, c5, c6 = st.columns(3)
        cond = c4.selectbox("车况", sorted(df["condition"].dropna().unique().tolist()))
        fuel = c5.selectbox("燃料", sorted(df["fuel"].unique().tolist()))
        trans = c6.selectbox("变速箱", sorted(df["transmission"].dropna().unique().tolist()))
        c7, c8 = st.columns(2)
        drive = c7.selectbox("驱动方式", sorted(df["drive"].dropna().unique().tolist()))
        region = c8.selectbox("挂牌地区", sorted(df["region"].unique().tolist()))
        submitted = st.form_submit_button("开始估价")

    if submitted:
        X_new = build_input_row(df, brand, cond, fuel, trans, drive, region, year, odo)
        pred = float(pipe.predict(X_new)[0])
        resid_std = 2450.0
        st.success(f"参考估价：${pred:,.0f}")
        st.caption(f"参考区间（±1 个测试集 RMSE）：${max(pred - resid_std, 0):,.0f} ~ ${pred + resid_std:,.0f}")
        st.caption("说明：估价为模型统计推断结果，未考虑车况实拍、事故记录与地区供需，不构成交易依据。")

elif page == "相似车推荐":
    st.title("相似车推荐（KNN）")
    car_id = st.selectbox("选择一台查询车辆", df["id"].tolist())
    q_idx = int(df.index[df["id"] == car_id][0])
    dist, ind = knn_model.kneighbors(knn_X[[q_idx]])
    neighbors = [int(i) for i in ind[0] if int(i) != q_idx][:5]
    sims = [1 / (1 + d) for d, i in zip(dist[0], ind[0]) if int(i) != q_idx][:5]

    q = df.loc[q_idx]
    st.write(f"查询车辆：**{q['manufacturer']} / {q['model']}**，{int(q['year'])} 年，"
             f"{int(q['odometer']):,} 英里，挂牌价 ${q['price']:,.0f}")

    rows = []
    for r, (i, s) in enumerate(zip(neighbors, sims), start=1):
        n = df.loc[i]
        rows.append({
            "序号": r, "编号": int(n["id"]),
            "车型": f"{n['manufacturer']} / {n['model']}",
            "年份": int(n["year"]), "里程(mi)": int(n["odometer"]),
            "价格($)": int(n["price"]), "相似度": round(float(s), 3),
        })
    rec = pd.DataFrame(rows)
    st.dataframe(rec, use_container_width=True, height=260)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(["查询车"] + [f"#{i}" for i in range(1, 6)],
           [q["price"]] + rec["价格($)"].tolist(),
           color=["#c0392b"] + ["#5dade2"] * 5)
    ax.set_ylabel("挂牌价格（美元）")
    st.pyplot(fig)
    st.caption("推荐基于车龄、里程、年均里程与品牌/车况/燃料/变速箱/驱动/地区独热特征的欧氏距离，已剔除查询车辆自身。")
