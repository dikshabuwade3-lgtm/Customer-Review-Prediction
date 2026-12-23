# Predicting Customer Ratings to Guide Engagement Strategy (Random Forest, Python)

An e-commerce marketplace sends every customer a review survey after an order. This analysis predicts, at the moment each survey goes out, how likely the customer is to leave a positive review. It then places every customer in one of 3 groups and sets out an engagement action for each group.

**Headline results (test months, April to August 2018)**

- The model ranks customers clearly better than a simple late-delivery rule: ROC-AUC 0.702 against 0.601.
- The 10% of orders it flags as likely negative hold **31.2% of all unhappy customers**.
- With the same number of contacts as the late-delivery rule, it finds **219 unhappy customers the rule cannot see**.
- Surveys sent before the parcel arrived got a 1 to 3 star review **80.6%** of the time, against 16.1% for the rest.

## How it works

![How the analysis works](process_flow.png)

---

## 1. Business problem

Unhappy customers write comments more often than happy ones. In the test months, 1 to 3 star reviews were 19.2% of all reviews but 31.3% of written reviews. Happy customers mostly stay silent.

The marketplace wants to act **before** the customer reviews:

- recover customers who are likely to be unhappy,
- check in with customers who could go either way,
- encourage happy customers to write a comment.

**Key question:** at the moment the review survey is sent, how likely is each customer to give a positive review, and what should the company do for each type of customer?

## 2. Data

- **Source:** a subset of the Brazilian E-Commerce Public Dataset by Olist ([Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)), licence CC BY-NC-SA 4.0.
- **Files used:** 8 CSV files in `data/raw/`: orders, order items, payments, reviews, products, sellers, customers, and category name translations.
- **Changes from the public files:**
  - The reviews file has 89,999 rows, a subset of the public file.
  - Dates are stored as `YYYY-MM-DD HH:MM:SS`, to the minute (seconds are always 00).
  - 2 missing category translations were added (`pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos`), and 5 English spellings were fixed.
  - The geolocation file is not used (see section 3.3).
- **Scope:** 89,198 orders with a review, purchased from January 2017 to August 2018, across all order statuses.

| Scope step | Orders left |
|---|---:|
| Review rows | 89,999 |
| Keep the first review per order | 89,552 |
| Drop "delivered" orders with no delivery date | 89,545 |
| Drop impossible dates (review or survey before purchase) | 89,489 |
| Keep purchases from January 2017 to August 2018 | **89,198** |

- **Target:** 1 if the review is 4 or 5 stars, 0 if it is 1 to 3 stars. 76.8% of orders in scope are positive.
- **Why all order statuses are kept:** orders that never arrived are some of the worst experiences. In each status with more than 100 orders, 61% to 86% of them got a 1-star review. Removing them would hide them.

## 3. Approach

### 3.1 Scoring moment

Each order is scored on the day its review survey is sent. The model may only use information known on that day.

The survey date follows a clear rule: 1 day after delivery for on-time orders, or 2 days after the promised date for late orders, even if the parcel has not arrived. This rule matches the actual send date for 91.9% of orders.

### 3.2 Cleaning rule

**Keep every order. Impossible values become empty. Missing values stay empty, because missing often means something went wrong.**

- 155 impossible carrier handover dates and 4 shipping deadlines dated 2020 were set to empty.
- 6 products with no weight or a weight of 0 got the median weight of their category.

### 3.3 Features (48)

| Group | Examples |
|---|---|
| Delivery | Survey sent before delivery, days early or late against the promise, delivery days, promised days |
| Delivery stages | Hours to payment approval, days to carrier handover, days in carrier transit, seller handover delay |
| Order contents | Number of items, number of sellers, price, freight, weight, volume, product photos |
| Product groups | 15 flags, one per product department (Olist's 73 categories mapped to 14 departments, plus unknown) |
| Payment | Flags for credit card, debit card, boleto (bank slip), voucher and other; payment total; instalments |
| Seller record | The seller's past share of 1 to 3 star reviews, past late rate and past order count, using only reviews that existed before the survey date |
| Customer and timing | Previous orders, customer region, purchase month, peak season |

Design choices:

- **Orders with more than 1 seller** use the worst case across their sellers: the worst past record and the latest handover.
- **No distance feature.** Olist's promised delivery time already reflects distance (rank correlation 0.62). The source location data also had errors: coordinates outside Brazil for some zip codes, and a wrong state for 35 sellers.

### 3.4 Model

- **Time-based split:** train on 2017, with reviews answered by the end of 2017 (37,907 orders), tune on January to March 2018 (19,146), test on April to August 2018 (29,445). The test months were used once, at the end.
- **Baselines:** the average positive share, and a late-delivery rule (survey sent before delivery, or delivered late).
- **Candidates:** logistic regression, random forest and gradient boosting, each with 2 to 4 settings.
- **Selection:** the best PR-AUC for unhappy customers on the tuning months. If 2 models are within 0.005, the simpler one wins. Random forest (0.682) was chosen over gradient boosting (0.683).
- **No oversampling,** because the groups depend on honest probabilities.

### 3.5 Groups

Each month, customers are ranked by their predicted probability of a positive review:

| Group | Share of orders | Action |
|---|---:|---|
| Likely negative | Lowest 10% | Proactive recovery before the review: the service team contacts the lowest scores first, and the rest get automated delivery updates and help links |
| Uncertain | Next 20% | Automated check-in: "Did everything arrive as expected?" |
| Likely positive | Top 70% | Review request inviting a written comment or photo |

The split is a business choice, not tuned on the data. Each company would set it by its own capacity and goals.

## 4. Key findings

### 4.1 Model performance (test months)

| | ROC-AUC | PR-AUC (unhappy) | Brier score |
|---|---:|---:|---:|
| Average | 0.500 | 0.192 | 0.156 |
| Late-delivery rule | 0.601 | 0.305 | 0.139 |
| **Random forest** | **0.702** | **0.473** | **0.131** |

- **ROC-AUC:** how often the model ranks a happy customer above an unhappy one. 0.5 is a coin toss.
- **PR-AUC:** how well the model finds unhappy customers without flagging too many happy ones.
- **Brier score:** the error of the predicted probabilities. Lower is better.

### 4.2 The groups separate customers clearly (test months)

| Group | Orders per month | Positive reviews | 1 to 2 stars | Share of all unhappy customers |
|---|---:|---:|---:|---:|
| Likely negative | 588 | 40.2% | 48.1% | 31.2% |
| Uncertain | 1,178 | 77.4% | 13.3% | 23.6% |
| Likely positive | 4,123 | 87.6% | 6.2% | 45.2% |

### 4.3 The model sees more than a simple rule

With the same number of contacts (1,828 orders):

| | Share actually unhappy | Share of all unhappy found |
|---|---:|---:|
| Late-delivery rule | 69.5% | 22.5% |
| Model | 73.9% | 23.9% |

The model found 219 unhappy customers whose orders the rule did not flag.

### 4.4 What the model relies on

The strongest signals, by permutation importance: number of items, the seller's past record, delivery days, days late against the promise, and carrier transit time.

Voucher use, previous orders and product department added almost nothing. Each was tested as a reasonable business idea, and the data did not support it. These are links in the data, not causes.

### 4.5 Two operational findings

| Finding | Share of orders | 1 to 3 star reviews | Against |
|---|---:|---:|---:|
| Survey sent before the parcel arrived | 4.8% | 80.6% | 16.1% for the rest |
| Order split across more than 1 seller | 1.7% | 58.8% | 18.3% for single-seller orders |

Together, these 2 types make up 64.5% of the likely-negative group. Among the remaining likely-negative orders, 32.5% are unhappy, against 22.6% in the uncertain group. This is where the model adds value beyond simple rules.

## 5. Recommendation

1. **Score every order when the survey is sent,** and act on the 3 groups as set out in section 3.5.
2. **Ask every customer for a review, with the same incentive for all.** The groups change the wording and timing, never who is asked. Asking only likely-happy customers is review gating, which major review platforms prohibit.
3. **Stop sending surveys before delivery.** 80.6% of these customers gave 1 to 3 stars.
4. **Check in on multi-seller orders,** and tell customers at checkout that these orders arrive in several parcels.
5. **Use the seller's past record in seller management.** It is the second strongest signal in the model.

### Scenario estimates (assumptions, not results)

The data contains no results from any recovery or review campaign. These figures show what the plan could be worth under stated assumptions.

| Assumption | Monthly effect (test-month average) |
|---|---|
| Recovery turns 20% of unhappy likely-negative customers happy | About 70 fewer 1 to 3 star reviews. Unhappy share falls from 19.2% to 18.0% |
| Happy likely-positive customers write 10 percentage points more comments | About 360 more written positive reviews. The 1 to 3 star share of written reviews falls from 31.3% to 27.1% |

**How to measure the real effect:** before roll-out, randomly hold out 10% of each group, who get only today's standard survey. After 8 weeks, compare rating mix, written-review rate and repeat orders between contacted and held-out customers.

## 6. Limitations and next steps

**Limitations**

- No campaign data, so all impact figures are scenarios.
- Groups are a fixed share of each month's orders. The level of unhappiness inside each group varies with how the month goes.
- Ratings are per order, not per product or seller. A poor rating on a multi-seller order cannot be tied to one seller.
- The model shows links, not causes.
- The model was trained on 2017 only. The tuning months had more unhappy customers (29.3%) than the test months (19.2%).

**Next steps**

- Comment text analysis: find the most common complaint topics in 1 to 3 star comments.
- Retrain the model on training plus tuning months before deployment.
- Test delaying surveys for late orders until delivery.
- Study multi-seller orders and split deliveries.
- Explain each customer's score, so agents know what went wrong.
- Track the model's accuracy month by month after launch.

## 7. Reproduction

**Requirements:** Python 3.11 or later.

```bash
pip install -r requirements.txt
cd notebooks
```

Run the notebooks in order. Each one reads the previous notebook's output from `data/processed/`, which is rebuilt on every run and not stored in the repository.

| Notebook | What it does | Run time |
|---|---|---|
| `01_data_scope.ipynb` | Selects the 89,198 orders in scope | Under 10 seconds |
| `02_data_preparation.ipynb` | Cleans the data and builds one row per order | Under 10 seconds |
| `03_features.ipynb` | Builds the 48 features at the survey date | Under 15 seconds |
| `04_model.ipynb` | Trains, selects and tests the model, and assigns groups | About 2 minutes |
| `05_engagement_plan.ipynb` | Group profiles, actions and scenario estimates | Under 5 seconds |

**Repository structure**

```
data/raw/            8 source CSV files
notebooks/           5 notebooks, run in order
outputs/figures/     charts
outputs/model/       metrics.json (the model file is rebuilt by notebook 04)
requirements.txt
```

---

Data: Brazilian E-Commerce Public Dataset by Olist, licence CC BY-NC-SA 4.0. Company names in review texts were replaced by Olist with names from Game of Thrones.
