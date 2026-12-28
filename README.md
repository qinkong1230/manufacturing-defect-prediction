**English** | [中文](README_CN.md)

# Machine Learning-Based Manufacturing Quality Defect Risk Prediction System

Personal project: binary defect risk prediction on manufacturing quality inspection data, with a FastAPI prediction API, SQLite prediction history, and a Streamlit frontend.

## Background

Uses a public manufacturing defects dataset (3,240 rows × 17 columns) with target variable `DefectStatus` (0 = low defect risk, 1 = high defect risk). The positive class accounts for about 84%, showing clear class imbalance, so model selection is mainly based on ROC-AUC.

## Method

- Data cleaning: deduplication and median imputation for missing values
- Preprocessing: Pipeline wrapping `SimpleImputer`, `StandardScaler`, and classifier
- Model comparison: LogisticRegression, RandomForest, XGBoost
- Evaluation metrics: Accuracy, F1, ROC-AUC, confusion matrix, ROC curve, feature importance
- Stability check: 5-fold cross-validation
- Ablation study: retrain XGBoost after removing `DefectRate` and `QualityScore`

## Main Results

| Model | Accuracy | F1 | AUC |
| :--- | :---: | :---: | :---: |
| XGBoost | 0.9506 | 0.9713 | 0.8483 |
| RandomForest | 0.9506 | 0.9713 | 0.8318 |
| LogisticRegression | 0.7377 | 0.8258 | 0.7928 |

- Selected XGBoost based on AUC
- 5-fold cross-validation AUC: mean 0.8882, std 0.1796
- Ablation study (without DefectRate and QualityScore): Accuracy 0.8102, F1 0.8939, AUC 0.7497
- Top features by importance: DefectRate, MaintenanceHours, QualityScore, ProductionVolume

![ROC Curve](results/roc_curve.png)
![Confusion Matrix](results/confusion_matrix.png)
![Feature Importance](results/feature_importance.png)

## Project Structure

```text
.
├── data/
│   └── data.csv
├── results/                     # Generated plots, comparison tables, and model
├── train.py
├── app_api.py
├── streamlit_app.py
├── requirements.txt
├── README.md
└── README_CN.md
```

## Modules

- `train.py`: model training, comparison, cross-validation, ablation study, and plot output
- `app_api.py`: FastAPI providing `/health`, `/predict`, and `/history`
- `streamlit_app.py`: Chinese prediction frontend that calls the API and displays recent prediction records
- `results/defect_model.pkl`: saved best model file after training
- `results/predictions.db`: SQLite prediction history database created automatically after starting the API

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model and generate plots:

```bash
python train.py
```

Start the API:

```bash
uvicorn app_api:app --reload --port 8000
```

Open another terminal and start the frontend:

```bash
streamlit run streamlit_app.py
```

Open <http://localhost:8501> in your browser.

## Data Source

data.csv is sourced from the public Kaggle dataset *Predicting Manufacturing Defects Dataset* (Author: Rabie El Kharoua, License: CC BY 4.0), used only for educational demonstration and algorithm verification.

Original link: <https://www.kaggle.com/datasets/rabieelkharoua/predicting-manufacturing-defects-dataset>

## Known Limitations

- Due to class imbalance, the model leans toward the high-risk class, with more false positives on the negative class.
- DefectRate and QualityScore are strongly correlated with the label, posing a potential data-leakage risk, which has been verified through the ablation study.
- The dataset is a ~3k-row public simulated dataset; generalization requires cross-batch validation.
- The 5-fold cross-validation mean AUC is high, but the standard deviation is relatively large, so stability is limited.
