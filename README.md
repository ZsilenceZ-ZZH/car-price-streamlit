# 二手车智能评估与相似车推荐

《Python 数据分析课程设计》期末项目 · 数据科学与大数据技术 · 曾梓浩（424470122）

Streamlit 单文件五页面应用：市场总览、车源搜索、车辆详情、智能估价、相似车推荐。
估价模型为随机森林（400 棵、深度 8、最小分裂 20），测试集 R² = 0.9136、MAE = 1521 美元；
相似车推荐使用标准化欧氏距离 KNN，剔除查询车自身后输出 Top-5。

## 目录结构

```
app.py                 Streamlit 入口（五个页面）
data/cars_clean.csv    治理后车源数据（7 988 条）
outputs/rf_model.pkl   随机森林 Pipeline（含预处理）
outputs/X_test.csv     训练特征列顺序（用于输入对齐）
requirements.txt       Python 依赖（已锁版本）
packages.txt           系统字体（Noto CJK，避免图表中文变方框）
.streamlit/config.toml 页面主题
```

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 部署到 Streamlit Community Cloud

1. 新建 GitHub 公开仓库，上传本目录全部文件（保持 `data/`、`outputs/` 的相对位置）；
2. 打开 https://share.streamlit.io ，用 GitHub 账号登录，点击 **New app**；
3. 选择仓库与 `main` 分支，**Main file path** 填 `app.py`，Python 版本选 3.12；
4. 点击 **Deploy**，首次构建约 2—5 分钟，完成后得到 `https://<app-name>.streamlit.app`。

> 若图表中文显示为方框，检查 `packages.txt` 是否已提交，其中安装了 `fonts-noto-cjk`。

## 数据与声明

数据为课程提供的 Craigslist 二手车挂牌教学化改编数据；价格为模型统计推断结果，
仅供学习演示，不构成交易依据。
