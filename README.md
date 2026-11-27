# Loan Default Risk Prediction

Can we flag risky borrowers *before* a loan is approved, using only what the bank knows at application time? I tested this on 8,505 Lending Club loans, of which only 1.7% defaulted.

**Short version:** Logistic Regression caught 64% of defaulters on the test split (ROC-AUC 0.69), but with only 4% precision, so I'd use it as a flag for manual review, not an automatic rejection. Random Forest and XGBoost looked 98% accurate and caught none of the defaulters. I dug into why.

## Business Problem

A lender needs to assess borrower risk **before approving a loan**. The model can only use information available at application time, with nothing from after approval that would leak the outcome.

Approving a bad loan costs the bank more than rejecting a good customer, so I treated **recall**, not accuracy, as the main metric throughout.

## Dataset

- Source: Lending Club loans sample (`loans_full_schema.csv`)
- 10,000 raw applications, 8,505 after cleaning (individual applications only)
- Heavy class imbalance: 141 defaulters (1.7%) vs 8,364 non-defaulters

## Project Structure

Everything is in one Jupyter notebook, organized into 12 phases:

1. **Business Understanding:** problem framing and the cost of a missed defaulter vs a false alarm
2. **Data Understanding:** column inventory and target variable construction
3. **Data Cleaning:** removing leaky columns, handling structural nulls and sentinel values
4. **Exploratory Data Analysis:** 10 visualizations using default rates (not counts), because of the imbalance
5. **Hypothesis Testing:** 5 tests at α = 0.01 (Mann-Whitney U, Chi-Square), with Q-Q plots to check assumptions
6. **Feature Engineering:** `loan_to_income_ratio`, `credit_stress_score`, `delinquency_risk_score`
7. **Preprocessing:** encoding, scaling (fit on train only), 80/20 stratified split
8. **Model Building:** Logistic Regression, Decision Tree, Random Forest, XGBoost
9. **Model Evaluation:** classification reports, ROC-AUC, threshold diagnosis, precision-recall tradeoff, 5-fold cross-validation, SMOTE comparison, hyperparameter tuning
10. **Feature Importance:** Random Forest importances and interpretation
11. **Business Recommendations**
12. **Conclusion**

## Key Findings

- **Only home ownership (p = 0.0089) and loan purpose (p = 0.0001)** were statistically significant on their own. Income, debt-to-income (DTI) and employment length were not. Yet DTI turned out to be the top feature in the Random Forest, so a variable can look useless alone and still matter in combination.
- **Random Forest and XGBoost both scored 0.00 recall.** In plain English: with only 1.7% defaulters, they almost always predicted "no default". Even for real defaulters, their highest predicted default probability was 0.12 (Random Forest) and 0.28 (XGBoost), well below the default 0.5 cutoff, so nothing got flagged. This persisted despite `class_weight='balanced'` and `scale_pos_weight`.
- **SMOTE did worse than `class_weight='balanced'`** for Logistic Regression, on both recall and ROC-AUC.
- **Cross-validation showed my 64% recall was optimistic.** Across 5 folds, recall was 50.4% ± 11.5%. The test set had only 28 defaulters, so the single split was noisy.
- **Hyperparameter tuning (GridSearchCV on `C`) gave no gain.** The default was already optimal, which suggests the ceiling comes from the data and the imbalance, not from tuning.

## Charts

![Default rate by loan purpose](Downloads/default_rate_by_purpose.png)

![Precision-recall tradeoff for Logistic Regression](Downloads/precision_recall_tradeoff.png)

![Top 15 most important features, Random Forest](Downloads/feature_importance.png)

## Model Results

| Model | Accuracy | Precision | Recall | ROC-AUC |
| --- | --- | --- | --- | --- |
| **Logistic Regression** | 0.71 | 0.04 | **0.64** | **0.69** |
| Decision Tree | 0.97 | 0.09 | 0.07 | 0.53 |
| Random Forest | 0.98 | 0.00 | 0.00 | 0.55 |
| XGBoost | 0.98 | 0.00 | 0.00 | 0.60 |

**Selected model: Logistic Regression**, recommended as a pre-screening flag for manual underwriter review, not an automated approve/reject system, because its precision is only 4%.

## Business Recommendations

1. Use debt-to-income ratio inside a **combined risk score**, not as a standalone cutoff. A hard DTI threshold would flag ~2,126 applicants to catch only 42 of the 141 historical defaulters.
2. Prioritize **debt consolidation loans** for underwriting review. They account for 47% of all historical defaults, mainly because of high volume, despite a modest 2% default rate.
3. Use Logistic Regression as a **pre-screening tool**, not the final decision-maker, given its precision-recall tradeoff.

## What I'd Try Next

- Choose a decision threshold by cost (missed defaulter vs false alarm) for Random Forest and XGBoost, instead of the default 0.5
- Calibrate predicted probabilities, since the tree models' scores were clearly off
- Test on a larger sample with more defaulters, since 28 in the test set makes every metric noisy

## Limitations

- The test set has only 28 defaulters, so metrics vary a lot (confirmed by cross-validation)
- Precision stays low (4%), so it's not suitable as an automated decision system on its own
- Tuning was limited to Logistic Regression's `C`

## Tech Stack

`pandas` · `numpy` · `scipy` · `scikit-learn` · `xgboost` · `imbalanced-learn` · `matplotlib` · `seaborn`

## How to Run

```
pip install pandas numpy scipy scikit-learn xgboost imbalanced-learn matplotlib seaborn
```

1. Clone this repo
2. Keep `loans_full_schema.csv` in the same folder as the notebook
3. Run `Loan_default_prediction_project.ipynb` from top to bottom
