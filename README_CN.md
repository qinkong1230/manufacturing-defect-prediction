|                      |        |
| -------------------- | ------ |
| [English](README.md) | **中文** |

# 基于机器学习的制造质检缺陷风险预测系统

个人项目：基于制造业质检数据做缺陷风险二分类预测，并提供 FastAPI 预测接口、SQLite 预测历史与 Streamlit 前端。

## 项目背景

使用公开制造业缺陷数据集（3240 行 × 17 列），目标变量为 `DefectStatus`（0=低缺陷风险，1=高缺陷风险）。正类约 84%，存在明显类别不平衡，因此主要按 ROC-AUC 选择模型。

## 方法

- 数据清洗：去重、缺失值中位数填充
- 预处理：Pipeline 封装 `SimpleImputer`、`StandardScaler` 与分类器
- 模型对比：LogisticRegression、RandomForest、XGBoost
- 评估指标：Accuracy、F1、ROC-AUC、混淆矩阵、ROC 曲线、特征重要性
- 稳定性验证：5 折交叉验证
- 消融实验：去掉 `DefectRate`、`QualityScore` 后重新训练 XGBoost

## 主要结果

| 模型                 | Accuracy |   F1   |   AUC  |
| :----------------- | :------: | :----: | :----: |
| XGBoost            |  0.9506  | 0.9713 | 0.8483 |
| RandomForest       |  0.9506  | 0.9713 | 0.8318 |
| LogisticRegression |  0.7377  | 0.8258 | 0.7928 |

- 按 AUC 选择 XGBoost
- 5 折交叉验证 AUC 均值 0.8882，标准差 0.1796
- 消融实验（去掉 DefectRate、QualityScore）：Accuracy 0.8102，F1 0.8939，AUC 0.7497
- 特征重要性前列：DefectRate、MaintenanceHours、QualityScore、ProductionVolume

![ROC 曲线](results/roc_curve.png)

![混淆矩阵](results/confusion_matrix.png)

![特征重要性](results/feature_importance.png)

## 项目结构

```text
.
├── data/
│   └── data.csv
├── results/                     # 运行生成的图表、对比表与模型
├── train.py
├── app_api.py
├── streamlit_app.py
├── requirements.txt
├── README.md
└── README_CN.md
```

## 模块说明

- `train.py`：训练、模型对比、交叉验证、消融实验与图表输出
- `app_api.py`：FastAPI 提供 `/health`、`/predict`、`/history`
- `streamlit_app.py`：中文预测前端，调用 API 并展示最近预测记录
- `results/defect_model.pkl`：训练后保存的最优模型文件
- `results/predictions.db`：API 启动后自动生成的 SQLite 预测历史库

## 运行方式

安装依赖：

```bash
pip install -r requirements.txt
```

训练模型并生成图表：

```bash
python train.py
```

启动 API：

```bash
uvicorn app_api:app --reload --port 8000
```

另开一个命令行启动前端：

```bash
streamlit run streamlit_app.py
```

浏览器打开 <http://localhost:8501>。

## 数据来源

data.csv 来源于 Kaggle 公开数据集 Predicting Manufacturing Defects Dataset（作者：Rabie El Kharoua，许可协议：CC BY 4.0），仅用于教育演示与算法验证。

原始链接：<https://www.kaggle.com/datasets/rabieelkharoua/predicting-manufacturing-defects-dataset>

## 已知局限

- 类别不平衡，模型偏向高风险类，负类误报偏多
- DefectRate、QualityScore 与标签强相关，存在潜在数据泄露风险，已通过消融实验验证
- 数据为千条级公开仿真数据，泛化能力需要跨批次验证
- 5 折交叉验证 AUC 均值较高但标准差偏大，稳定性有限
