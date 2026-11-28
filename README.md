# Walmart M5 Demand Forecasting

## Question

Can machine learning forecast Walmart item-level sales 28 days ahead better
than the simple rules a planner would use?

## Data

[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
(Kaggle), store **CA_1**: 3,049 items, 2011-01-29 to 2016-05-22, with the last
28 days held out as the test set.

The data is not included in this repo. To reproduce:

1. Download `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv`
   from the Kaggle competition page above (requires a free Kaggle account and
   accepting the competition rules).
2. Place all three files in a `data/` folder at the repo root.

## Method

Three families of forecasters, all scored on the same 28 held-out days:

- **Baselines**: same day last week (seasonal naive), and a 28-day moving
  average per item.
- **LightGBM, 1 model**: a single global Tweedie model across all items in
  the store, built from lag/rolling/price/calendar features where every lag
  is >= 28 days — so one forecast origin can cover the full 28-day horizon
  without the model ever seeing data from inside the forecast gap
  (`step1_forecast.py`).
- **LightGBM, 4 weekly**: four models, one per 7-day block of the horizon,
  each allowed to use fresher data for nearer days (week 1 needs lags only
  >= 7 days old, week 4 still needs >= 28 days) (`step2_horizons.py`).

**Metrics**: RMSSE (the M5 competition metric's per-series building block —
squared error scaled by each item's own training-period variability, so
fast- and slow-sellers count equally), item WAPE (weighted absolute
percentage error), and store-total daily error (aggregate bias across all
items for each test day).

## Results

Copied directly from the raw output of `python step2_horizons.py --store CA_1`:

```
Method                     RMSSE   Item WAPE   Store-total error
Same day last week         0.982       86.8%                7.2%
28-day average             0.764       74.8%               15.1%
LightGBM, 1 model          0.752       73.7%                5.2%
LightGBM, 4 weekly         0.745       72.3%                4.7%

RMSSE by forecast week:
Week            28-day average     LightGBM, 1 model    LightGBM, 4 weekly
1                        0.682                 0.682                 0.667
2                        0.714                 0.713                 0.705
3                        0.748                 0.734                 0.729
4                        0.713                 0.697                 0.697
```

Both LightGBM models beat both baselines on every metric. Splitting into
four per-week models adds a further, consistent improvement over the single
28-day model — largest in week 1, where the fresher lag features help most.

![Daily store-total sales: actual vs. forecast](charts/daily_store_forecast.png)

![RMSSE by forecast week](charts/rmsse_by_week.png)

## Running it

```
python -m venv .venv
.venv/Scripts/activate   # or source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

python step1_forecast.py --store CA_1
python step2_horizons.py --store CA_1
python step3_charts.py --store CA_1
```
