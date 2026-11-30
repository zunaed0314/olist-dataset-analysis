# Olist E-Commerce Analytics

**Data Analytics Project, Group 2**

An end-to-end PySpark analysis of the [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (about 100k orders, 2016 to 2018). The notebook goes from raw CSVs to cleaned analytical tables, exploratory analysis, customer segmentation, recommenders, late-delivery prediction, statistical validation and review text analysis. All monetary values are in Brazilian reais (R$).

## Key findings

- **Late delivery is the biggest driver of bad reviews.** On-time orders average 4.29 stars, late orders 2.27. The gap is about 2 stars (-2.03, 95% CI -2.06 to -1.99) even after controlling for price, freight, basket size, promised window, destination state and category. This is an observational association, not proof of causation.
- **Almost every customer buys once.** 97% of customers placed a single order. One lapsed, high-spend segment is 33.8% of customers but 61% of revenue.
- **Revenue has plateaued.** Sales peaked in November 2017 (R$1.17M from 7,421 orders) and have stayed at roughly R$1.0M to R$1.15M a month since. Sao Paulo alone is 37% of revenue, and SP, RJ and MG together are 63%.
- **Baskets are small.** The average order has 1.14 items, and 90% of orders contain exactly one item.
- **Co-purchase with a popularity fallback is the best recommender.** It reaches a 6.75% hit rate (95% CI 5.76 to 7.66) against 3.06% for the popularity baseline, with 100% coverage. ALS alone does worse than the baseline (1.63%), because with so many one-order customers there is little signal for matrix factorisation to learn from.
- **Late-delivery prediction: a negative result.** None of the fitted models beat a one-line rule on the held-out period. Ranking orders by promised delivery window alone gives AUC 0.745 and finds 41% of late orders in the riskiest 10% (a 4.1x lift). Delivery slack gives the best AUC, 0.771, while the gradient-boosted trees reach 0.666.
- **Review text separates good from bad.** A logistic regression on Portuguese comments reaches held-out AUC 0.965 (36,450 comments). Complaints on late orders are mostly about the product never arriving (51%). Complaints on on-time orders are about the product itself, with 18.5% mentioning wrong, defective, damaged or fake items.

## What is in the notebook

| #   | Section                         | Output                                                                                       |
| --- | ------------------------------- | -------------------------------------------------------------------------------------------- |
| 1   | Setup                           | Spark session, configuration                                                                 |
| 2   | Load data                       | The 9 source tables                                                                          |
| 3   | Build analytical tables         | A line-item table and an order-level table (one row per item / per order)                    |
| 4   | Data quality and missing values | Validation checks, null report, cleaning rules                                               |
| 5   | Review translation              | English versions of a sample of review comments (optional)                                   |
| 6   | Exploratory analysis            | Categories, sales, payments, states, baskets, delivery, price vs freight, reviews            |
| 7   | Time-series analysis            | Trend, rolling averages, growth, weekday and hour patterns                                   |
| 8   | Customer segmentation           | RFM + K-Means                                                                                |
| 9   | Recommendation system           | ALS, co-purchase and hybrid recommenders, evaluated against a popularity baseline            |
| 10  | Late-delivery prediction        | Time-based split, logistic regression and gradient-boosted trees, compared with simple rules |
| 11  | Statistical validation          | Robust-error regression and bootstrap confidence intervals                                   |
| 12  | Review text analysis            | What customers write in Portuguese, and why scores are low                                   |
| 13  | Summary                         | Key results computed from the data                                                           |

### Design decisions worth knowing

- **Two tables at clear grains instead of one big merge.** Orders can have several items, payment rows and reviews, so joining everything duplicates rows and inflates any `SUM`. The notebook builds `items_fact` (one row per order item) and `orders_fact` (one row per order).
- **Customers are identified by `customer_unique_id`.** In Olist, `customer_id` is generated per order, so grouping by it makes every customer look like a one-time buyer.
- **Reviews are read with `multiLine=True` and `escape='"'`.** Comments contain line breaks inside quoted text, and Spark's default reader splits them into extra rows.
- **Only complete months are analysed** (January 2017 to August 2018), and the lateness model uses a time-based split (train before 1 June 2018, test June to August 2018) with no information from after the order ships.

## Tech stack

- Google Colab (or any local Python environment with Spark)
- PySpark and Spark MLlib (SQL, `Pipeline`, `KMeans`, `ALS`, `LogisticRegression`, `GBTClassifier`, text feature transformers)
- pandas, NumPy, Matplotlib
- `deep-translator` (optional, for the review translation sample)

Statistical methods (Welch confidence intervals, OLS with HC1 robust standard errors, bootstrap intervals) are implemented directly in NumPy and pandas.

## How to run

### 1. Get the data

The dataset is not included in this repository. Download the nine CSV files from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

### 2. Run in Google Colab

1. Upload the CSV files to `MyDrive/DA/` in your Google Drive.
2. Open the notebook in Colab and run all cells. The first cell mounts Drive and copies the files to local disk once, which makes Spark reads much faster.

### 3. Or run locally

1. Install the dependencies:

   ```bash
   pip install pyspark pandas numpy matplotlib deep-translator
   ```

2. Point the notebook at the folder holding the CSVs (the default is `./data/`):

   ```bash
   export OLIST_DATA_DIR=/path/to/csvs
   ```

3. Run the notebook.

### Optional settings

| Setting                                      | Effect                                             |
| -------------------------------------------- | -------------------------------------------------- |
| `OLIST_TRANSLATE=0` (environment variable)   | Skips the review translation section               |
| `TRANSLATE_LIMIT` (setup cell, default 2000) | Size of the random sample of comments to translate |
| `SEED` (setup cell, default 42)              | Random seed used for sampling and models           |

Translation uses a free online service, so it is capped to a sample. The full text analysis in section 12 uses the original Portuguese and does not depend on it.

## Credits

Data Analytics Project, Group 2. Dataset: Olist, via Kaggle.
