import os
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

TARGET = "DefectStatus"
FEATURE_COLUMNS = [
    "ProductionVolume", "ProductionCost", "SupplierQuality", "DeliveryDelay",
    "DefectRate", "QualityScore", "MaintenanceHours", "DowntimePercentage",
    "InventoryTurnover", "StockoutRate", "WorkerProductivity", "SafetyIncidents",
    "EnergyConsumption", "EnergyEfficiency", "AdditiveProcessTime",
    "AdditiveMaterialCost",
]


def main():
    os.makedirs("results", exist_ok=True)
    df = pd.read_csv("data/data.csv")
    print("原始数据:", df.shape)
    print("重复行:", df.duplicated().sum())
    print("缺失值:\n", df.isna().sum())
    print("目标分布:\n", df[TARGET].value_counts(normalize=True))

    df = df.drop_duplicates().copy()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
            )),
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
            )),
        ]),
        "XGBoost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=5,
                eval_metric="logloss",
                random_state=42,
            )),
        ]),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        results.append({"model": name, "accuracy": acc, "f1": f1, "auc": auc})
        print(f"\n{name}")
        print(classification_report(y_test, y_pred))

    results_df = pd.DataFrame(results).sort_values("auc", ascending=False)
    print("\n模型对比:\n", results_df)

    best_name = results_df.iloc[0]["model"]
    best_model = models[best_name]

    cv_scores = cross_val_score(
        best_model,
        X,
        y,
        cv=5,
        scoring="roc_auc",
        n_jobs=1,
    )
    print("\n5折交叉验证 AUC:")
    print("均值:", round(float(cv_scores.mean()), 4))
    print("标准差:", round(float(cv_scores.std()), 4))

    joblib.dump(
        {"model": best_model, "feature_columns": FEATURE_COLUMNS, "model_name": best_name},
        "results/defect_model.pkl",
    )
    print(f"\n已保存最优模型: {best_name}")

    results_df = results_df.rename(columns={
        "model": "模型",
        "accuracy": "准确率",
        "f1": "F1分数",
        "auc": "AUC值",
    })
    results_df.to_csv("results/model_comparison.csv", index=False, encoding="utf-8-sig")

    # 特征重要性
    clf = best_model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        importance = pd.Series(clf.feature_importances_, index=FEATURE_COLUMNS)
        importance = importance.sort_values(ascending=False)
        importance.to_csv("results/feature_importance.csv")
        plt.figure(figsize=(8, 5))
        importance.head(10).plot(kind="barh")
        plt.title("影响缺陷状态的前10个关键特征")
        plt.tight_layout()
        plt.savefig("results/feature_importance.png", dpi=150)
        plt.close()

    # 混淆矩阵
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("混淆矩阵")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)
    plt.close()

    # ROC
    from sklearn.metrics import RocCurveDisplay
    RocCurveDisplay.from_estimator(best_model, X_test, y_test)
    plt.title("ROC曲线")
    plt.tight_layout()
    plt.savefig("results/roc_curve.png", dpi=150)
    plt.close()

def run_ablation():
    df = pd.read_csv("data/data.csv").drop_duplicates().copy()
    y = df[TARGET]

    drop_cols = ["DefectRate", "QualityScore"]
    ablation_features = [c for c in FEATURE_COLUMNS if c not in drop_cols]
    X_ab = df[ablation_features]

    X_train, X_test, y_train, y_test = train_test_split(
        X_ab, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            eval_metric="logloss",
            random_state=42,
        )),
    ])
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)

    print("\n消融实验（去掉 DefectRate、QualityScore，XGBoost）:")
    print("Accuracy:", round(float(acc), 4))
    print("F1:", round(float(f1), 4))
    print("AUC:", round(float(auc), 4))

    return {"accuracy": acc, "f1": f1, "auc": auc}

if __name__ == "__main__":
    main()
    run_ablation()