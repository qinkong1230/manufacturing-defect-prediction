import requests
import streamlit as st

st.set_page_config(page_title="制造质量缺陷预测系统", layout="wide")
st.title("制造质量缺陷预测系统")

API_URL = "http://127.0.0.1:8000"

# 英文列名 -> 中文显示名
FIELD_LABELS = {
    "ProductionVolume": "生产数量",
    "ProductionCost": "生产成本",
    "SupplierQuality": "供应商质量评分",
    "DeliveryDelay": "交付延迟天数",
    "DefectRate": "缺陷率(%)",
    "QualityScore": "质量评分",
    "MaintenanceHours": "维护工时",
    "DowntimePercentage": "停机比例(%)",
    "InventoryTurnover": "库存周转率",
    "StockoutRate": "缺货率",
    "WorkerProductivity": "工人生产率",
    "SafetyIncidents": "安全事故次数",
    "EnergyConsumption": "能耗",
    "EnergyEfficiency": "能源效率",
    "AdditiveProcessTime": "增材工艺时间",
    "AdditiveMaterialCost": "增材材料成本",
}

defaults = {
    "ProductionVolume": 500.0,
    "ProductionCost": 12000.0,
    "SupplierQuality": 88.0,
    "DeliveryDelay": 2.0,
    "DefectRate": 2.5,
    "QualityScore": 80.0,
    "MaintenanceHours": 10.0,
    "DowntimePercentage": 2.0,
    "InventoryTurnover": 6.0,
    "StockoutRate": 0.05,
    "WorkerProductivity": 90.0,
    "SafetyIncidents": 3.0,
    "EnergyConsumption": 2500.0,
    "EnergyEfficiency": 0.3,
    "AdditiveProcessTime": 5.0,
    "AdditiveMaterialCost": 250.0,
}

with st.form("predict_form"):
    cols = st.columns(4)
    values = {}
    for i, (key, default_val) in enumerate(defaults.items()):
        with cols[i % 4]:
            values[key] = st.number_input(
                FIELD_LABELS.get(key, key),
                value=float(default_val),
                format="%.4f",
            )
    submitted = st.form_submit_button("开始预测")

if submitted:
    try:
        r = requests.post(f"{API_URL}/predict", json=values, timeout=10)
        r.raise_for_status()
        result = r.json()

        pred_text = result.get("label", "")

        st.success(
            f"预测结果：{pred_text}（高风险概率：{result.get('probability', 0):.2%}）"
        )
        st.caption(f"使用模型：{result.get('model', '')}")
    except Exception as e:
        st.error(f"调用预测接口失败：{e}")

st.subheader("最近预测记录")
try:
    r = requests.get(f"{API_URL}/history", timeout=10)
    r.raise_for_status()
    rows = r.json()

    if rows:
        show_rows = []
        for row in rows:
            pred = row.get("prediction")
            show_rows.append({
                "时间": row.get("ts", ""),
                "模型": row.get("model_name", ""),
                "预测结果": "高缺陷风险" if pred == 1 else "低缺陷风险",
                "高风险概率": f"{row.get('probability', 0):.2%}",
            })
        st.dataframe(show_rows, use_container_width=True)
    else:
        st.info("暂无预测记录")
except Exception as e:
    st.warning(f"获取历史记录失败：{e}")