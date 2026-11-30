# FlowCast – Smart Traffic Flow Prediction System

## 1. Project Overview

FlowCast is a machine learning-based traffic prediction system designed to analyse historical traffic data and forecast future traffic conditions across 25 road segments.

The system predicts traffic volume, average speed, congestion levels, travel time and accident risk at four future horizons: 30, 60, 90 and 120 minutes.

## 2. Key Features

- Multi-horizon traffic volume forecasting.
- Average speed prediction.
- Four-level congestion classification:
  - Free-flow
  - Moderate
  - Heavy
  - Severe
- Travel time estimation.
- Accident risk classification.
- Prediction confidence and uncertainty analysis.
- Exploratory Data Analysis (EDA).
- Model evaluation and comparison.
- Saved machine learning models for reuse.

## 3. Dataset

The project uses historical traffic data covering January to May 2025 across 25 road segments.

The processed feature dataset contains 176,701 records and 54 columns.

Data preparation includes:
- Data cleaning and validation.
- Handling missing and duplicate records.
- Feature engineering.
- Time-based feature extraction.
- Lag and rolling features.
- Future target generation for multiple prediction horizons.

## 4. Machine Learning Models

The project implements and evaluates multiple machine learning approaches:

| Task | Models |
|---|---|
| Traffic volume | XGBoost, Linear Regression, Decision Tree, Random Forest |
| Average speed | XGBoost |
| Congestion | Random Forest, SVM |
| Accident risk | XGBoost, SVM |
| Travel time | Random Forest |
| Sequence forecasting | LSTM |

Models are saved in the `models/` directory.

## 5. Prediction Horizons

FlowCast supports four prediction horizons:

- 30 minutes
- 60 minutes
- 90 minutes
- 120 minutes

## 6. Evaluation

Models are evaluated using appropriate metrics:

- MAE
- RMSE
- MAPE
- Accuracy
- Macro F1-score
- Balanced Accuracy
- ROC-AUC
- PR-AUC

Model comparisons and evaluation reports are stored in `reports/`.

Detailed model documentation is available in `docs/model_cards/`.

## 7. Project Structure

```text
flowcast/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── reports/
├── docs/
│   └── model_cards/
│
├── notebooks/
│   └── FlowCast_EDA.ipynb
│
├── streamlit_app.py
├── README.md
└── requirements.txt
```

## 8. Installation

Clone or download the project and navigate to its root directory.

Install dependencies:

```bash
pip install -r requirements.txt
```

## 9. Running the Application

Run the Streamlit application using:

```bash
python -m streamlit run streamlit_app.py
```

## 10. Exploratory Data Analysis

The EDA notebook is available at:

`notebooks/FlowCast_EDA.ipynb`

It explores traffic distributions, congestion patterns, road segments, weather variables, data quality and feature correlations.

## 11. Project Status

FlowCast is a multi-horizon traffic prediction project developed using Python and machine learning.

Model performance is documented through evaluation reports. Some target performance thresholds remain unmet, particularly congestion Macro F1 and accident risk ROC-AUC. These limitations should be considered when interpreting predictions.

## 12. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Streamlit
- Joblib
- Jupyter Notebook

---

**Project:** FlowCast – Smart Traffic Flow Prediction System  
**Domain:** Artificial Intelligence and Machine Learning  
**Prediction Horizons:** 30, 60, 90 and 120 minutes