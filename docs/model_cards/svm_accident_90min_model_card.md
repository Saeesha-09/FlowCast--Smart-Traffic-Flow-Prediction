# FlowCast Model Card

## Model Information

- **Task:** Svm Accident
- **Model:** Linear Support Vector Machine
- **Forecast Horizon:** 90 minutes
- **Model File:** `models/accident_svm_90min.joblib`
- **Evaluation Source:** `reports/svm_baseline_comparison.csv`

## Intended Use

This model is part of FlowCast, a traffic forecasting
and analysis system covering 25 road segments.

It is intended for experimental traffic forecasting,
congestion classification, or accident-risk analysis
for the specified forecast horizon.

## Evaluation Results

| Metric | Result |
|---|---:|
| features | 33.0000 |
| accuracy | 0.6083 |
| macro_f1 | 0.3907 |
| balanced_accuracy | 0.5757 |
| roc_auc | 0.5908 |
| pr_auc | 0.0149 |

## Limitations

- Performance depends on data quality and coverage.
- Evaluation uses the existing test dataset.
- Results may vary across roads, weather conditions and time periods.
- Accident-risk estimates are experimental and should not be treated as operational warnings.
- These results do not establish real-world reliability.

## Reproducibility

- **Project:** FlowCast
- **Forecast horizon:** 90 minutes
- **Evaluation source:** `reports/svm_baseline_comparison.csv`
- **Retraining:** Not performed by this generator.

