# KOBİ Fraud Engine

Fraud and anomaly detection on financial transactions, in two parts:

1. **SME engine:** flags risky outgoing payments in company bank transactions.
2. **Credit card classification:** compares models on a public, highly imbalanced fraud dataset.

## 1. SME engine

| Layer | Method | What it catches |
| --- | --- | --- |
| Rules | Same day, same recipient, same amount | Duplicate payments |
| Statistics | z-score per supplier (> 3) | Unusually high amounts for that supplier |
| Machine learning | Isolation Forest on hour, weekday and amount | Transactions that look unlike the rest |

SHAP shows which features drive the Isolation Forest decisions.

### Results on synthetic data

The notebook generates one year of synthetic bank data: 1,153 transactions, 711 of them outgoing, with 5 planted fraud scenarios.

| Scenario | Caught | Layer |
| --- | --- | --- |
| High-value transfer at 03:22 | Yes | Isolation Forest |
| Transfer to an unknown person at 02:45 | Yes | Isolation Forest |
| Duplicate invoice payment | Yes | Rules |
| Unusually high stationery payment | Yes | z-score |
| Payment split into three parts (smurfing) | No | - |

The engine flagged 7 payments in total. Two were normal payments, and one was the legitimate first half of the duplicate pair.

**Next step:** add a rule for several payments to the same recipient within a short time.

## 2. Credit card classification

- Data: [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB), 284,807 transactions, 492 frauds
- Models: Isolation Forest, Random Forest, XGBoost
- Imbalance: stratified split, class weights, SMOTE on the training set only
- Evaluation: confusion matrix, precision, recall

## How to run

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn shap matplotlib joblib jupyter
```

1. Download `creditcard.csv` from Kaggle into the same folder as `kobi_fraud_engine.ipynb`.
2. Run the notebook from top to bottom. The first cell creates `kobi_banka_hareketleri_sentetik.csv`.
