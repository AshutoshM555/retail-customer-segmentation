# Retail customer segmentation and repeat-purchase prediction

Predicts which online-retail customers will order again within 90 days, and groups customers into actionable segments. Built on the UCI Online Retail II dataset (about 1.07 million transaction lines, Dec 2009 to Dec 2011), with a Streamlit app for exploring the results.

Final capstone project, Leapfrog Data Science program.

## Highlights

- **Time-aware validation.** Features use only orders before a cutoff date, and the model is tested on a later period it never saw, so there is no data leakage.
- **Final model:** Logistic Regression (tuned), ROC-AUC 0.810 on the held-out period.
- **Business value:** the top 20% of customers by score contain 43% of the repeat buyers (2.2x better than random).
- **Four customer segments** with very different repeat chances, from 71% (Champions) to 13% (Lost / inactive).

## Data

- Source: [Online Retail II, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0).
- 1,067,371 raw lines: invoice, product, quantity, price, customer ID, country, date.
- Download `online_retail_II.xlsx` and place it in the project folder. It is not included in this repo.

## Approach

**Cleaning**
- Removed 34,335 duplicate rows, non-product codes (postage, bank charges and similar), and rows with a zero or negative price or quantity.
- Removed rows without a customer ID (about 22.6% of sale lines), because they cannot be tracked over time.
- Matched each cancellation to the earlier sale it reverses and netted it out, so cancelled bulk orders do not count as revenue.

**Features** (built per customer at weekly cutoff dates, using only earlier orders)
- Recency, frequency, total spend, average order value, tenure.
- Orders and spend in the last 30 and 90 days, spend in the 90 days before that, and the spend trend.
- Average gap between orders and an overdue ratio (days since last order divided by the usual gap).
- Average items per order and return rate.

**Label:** 1 if the customer places another order within the 90 days after the cutoff.

**Validation**
- Chronological split: the last 13 weekly cutoffs (about three months, Jun to Sep 2011) are the test set.
- Training stops 90 days before the test period, so no training label overlaps it.
- Hyperparameters are tuned with three time-aware cross-validation folds on ROC-AUC.

**Models:** Logistic Regression, Random Forest and Gradient Boosting, each default and tuned, compared with two baselines (always predict "no", and a rule using only recency).

**Segmentation:** K-Means (K=4) on log-scaled recency, frequency and spend.

## Results

Test set (66,111 customer snapshots, 37.2% repeat rate). Tuned models are shown at a 0.5 cutoff.

| Model | ROC-AUC | PR-AUC | CV ROC-AUC |
|---|---|---|---|
| Logistic Regression (tuned) | 0.810 | 0.746 | 0.786 |
| Random Forest (tuned) | 0.814 | 0.752 | 0.785 |
| Gradient Boosting (tuned) | 0.813 | 0.752 | 0.784 |
| Baseline: ordered within 120 days | 0.769 | 0.632 | n/a |
| Baseline: always "no" | 0.500 | 0.372 | n/a |

The three tuned models are effectively tied, so the simplest one, Logistic Regression, was chosen using cross-validated ROC-AUC rather than the test score.

**Final model at the app threshold of 0.40:** precision 0.696, recall 0.619, F1 0.655.

- The threshold is a business choice that favours recall, because missing a likely buyer costs more than contacting a non-buyer.
- A threshold tuned on validation folds (0.59) did not transfer to the test period because repeat rates change with the season, and it cut recall to 0.385. It is not used.
- On F1 alone the model is about level with the recency-only rule (0.655 vs 0.652). The model's advantage is better ranking (ROC-AUC 0.810 vs 0.769), which is what the lift table below shows.

**Lift on the test set**

| Top share of customers contacted | Repeat buyers captured | Hit rate | Lift |
|---|---|---|---|
| 5% | 12.7% | 94.7% | 2.54 |
| 10% | 24.3% | 90.5% | 2.43 |
| 20% | 43.1% | 80.3% | 2.16 |
| 30% | 57.9% | 71.9% | 1.93 |
| 50% | 78.8% | 58.7% | 1.58 |

## Customer segments

| Segment | Customers | Avg days since last order | Avg orders | Avg spend | Predicted repeat chance |
|---|---|---|---|---|---|
| Champions | 1,152 | 27 | 19.4 | £10,365 | 71% |
| New & promising | 1,234 | 27 | 3.0 | £832 | 41% |
| Lapsing regulars | 1,474 | 222 | 5.1 | £1,865 | 30% |
| Lost / inactive | 1,979 | 392 | 1.4 | £314 | 13% |

## Streamlit app

Run `streamlit run app.py`. Four tabs:

- **Predict a customer:** enter a customer's order history and get the chance of ordering again and their segment.
- **Segments:** segment profiles, sizes and a spend-versus-orders chart.
- **Who to contact:** ranked lists of likely repeat buyers or win-back targets, with CSV download.
- **Model performance:** metrics, model comparison and lift.

![Predict a customer](screenshots/predict.png)

![Segments](screenshots/segments.png)

![Model performance](screenshots/performance.png)

## Project structure

```
01_eda_feature_engineering_v2.ipynb   cleaning, EDA, feature engineering
02_modeling_segmentation_v2.ipynb     modeling, tuning, evaluation, segmentation
app.py                                Streamlit app
requirements.txt
.streamlit/config.toml                app theme
data/                                 processed tables (raw data not included)
models/                               saved models and metrics
```

## How to run

1. Install dependencies: `pip install -r requirements.txt`
2. Download `online_retail_II.xlsx` (link above) into the project folder.
3. Run `01_eda_feature_engineering_v2.ipynb`, then `02_modeling_segmentation_v2.ipynb`. The second notebook takes several minutes because of hyperparameter tuning.
4. Start the app: `streamlit run app.py`

## Limitations

- Features describe past purchase behaviour only. There are no marketing, product-category or demographic signals.
- Two years of data from one retailer with strong autumn seasonality, so results may not transfer to other periods or businesses.
- Weekly snapshots overlap in time, so the same customer appears many times. Time-aware validation limits this optimism but does not remove it.
- Customers without a customer ID are excluded.
