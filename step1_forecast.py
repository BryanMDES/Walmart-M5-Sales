"""
Step 1: Walmart demand forecasting (M5) — baselines vs. a LightGBM global model.

Question: can a machine learning model forecast the next 28 days of item-level
sales better than the simple rules a planner would use?

Data: Kaggle "M5 Forecasting - Accuracy" competition. Put these 3 files in ./data/:
  sales_train_evaluation.csv, calendar.csv, sell_prices.csv

Run:  python step1_forecast.py --store CA_1
"""
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb

H = 28  # forecast horizon (days) — same as the competition

p = argparse.ArgumentParser()
p.add_argument("--store", default="CA_1")
p.add_argument("--data", default="data")
args = p.parse_args()

# ---------- 1. Load one store and reshape to one row per item per day ----------
sales = pd.read_csv(f"{args.data}/sales_train_evaluation.csv")
sales = sales[sales.store_id == args.store]
cal = pd.read_csv(f"{args.data}/calendar.csv", parse_dates=["date"])
prices = pd.read_csv(f"{args.data}/sell_prices.csv")
prices = prices[prices.store_id == args.store]

id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
df = sales.melt(id_vars=id_cols, var_name="d", value_name="sales")
df = df.merge(cal, on="d", how="left")
df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
df = df[df.sell_price.notna()]                 # item not on the shelf yet -> drop
df = df.sort_values(["id", "date"]).reset_index(drop=True)
state = df.state_id.iloc[0]

last_day = df.date.max()
test_start = last_day - pd.Timedelta(days=H - 1)
is_test = df.date >= test_start
print(f"Store {args.store}: {df.id.nunique():,} items, "
      f"{df.date.min().date()} to {last_day.date()}, test = last {H} days\n")

# ---------- 2. Features (every lag >= 28 so all 28 days can be forecast at once) ----------
g = df.groupby("id")["sales"]
for lag in [28, 35, 42, 49, 56, 364]:
    df[f"lag_{lag}"] = g.shift(lag)
for w in [7, 28, 56]:
    df[f"rmean_28_{w}"] = g.transform(lambda s: s.shift(28).rolling(w).mean())
df["rstd_28_28"] = g.transform(lambda s: s.shift(28).rolling(28).std())

df["price_rel"] = df.sell_price / df.groupby("id").sell_price.transform("mean")
df["price_chg"] = df.sell_price / df.groupby("id").sell_price.shift(7) - 1
df["dow"] = df.date.dt.dayofweek
df["dom"] = df.date.dt.day
df["month"] = df.date.dt.month
df["snap"] = df[f"snap_{state}"]
df["event"] = df.event_name_1.notna().astype(int)
for c in ["item_id", "dept_id", "cat_id", "event_type_1"]:
    df[c] = df[c].astype("category")

features = ([c for c in df.columns if c.startswith(("lag_", "rmean_", "rstd_"))] +
            ["sell_price", "price_rel", "price_chg", "dow", "dom", "month", "snap",
             "event", "event_type_1", "item_id", "dept_id", "cat_id"])

# ---------- 3. Baselines a planner might use ----------
test = df[is_test].copy()
train = df[~is_test]
last_week = train[train.date > train.date.max() - pd.Timedelta(days=7)]
lw = last_week.set_index(["id", "dow"]).sales
test["pred_seasonal_naive"] = [lw.get((i, d), 0) for i, d in zip(test.id, test.dow)]
ma28 = train[train.date > train.date.max() - pd.Timedelta(days=28)].groupby("id").sales.mean()
test["pred_ma28"] = test.id.map(ma28).fillna(0)

# ---------- 4. LightGBM global model (one model for all items) ----------
fit = train[train.lag_56.notna()]
val_mask = fit.date > fit.date.max() - pd.Timedelta(days=H)    # last 28 train days = early-stop set
dtr = lgb.Dataset(fit.loc[~val_mask, features], fit.loc[~val_mask, "sales"])
dva = lgb.Dataset(fit.loc[val_mask, features], fit.loc[val_mask, "sales"])
params = dict(objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.05,
              num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=0.1, verbose=-1)
model = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
test["pred_lgbm"] = model.predict(test[features], num_iteration=model.best_iteration)

# ---------- 5. Score ----------
# RMSSE (the M5 metric's building block): error scaled by each item's own
# day-to-day variability, so slow and fast sellers count equally.
scale = train.groupby("id").sales.apply(lambda s: np.mean(np.diff(s.values) ** 2))
scale = scale.replace(0, np.nan)

def score(col):
    e = test.assign(se=(test.sales - test[col]) ** 2).groupby("id").se.mean()
    rmsse = np.sqrt(e / scale).dropna().mean()
    wape = (test.sales - test[col]).abs().sum() / test.sales.sum()
    daily = test.groupby("date")[["sales", col]].sum()
    store_err = (daily.sales - daily[col]).abs().sum() / daily.sales.sum()
    return rmsse, wape, store_err

print(f"{'Method':<26}{'RMSSE':>8}{'Item WAPE':>12}{'Store-total error':>20}")
for col, name in [("pred_seasonal_naive", "Same day last week"),
                  ("pred_ma28", "28-day average"),
                  ("pred_lgbm", "LightGBM")]:
    r, w, s = score(col)
    print(f"{name:<26}{r:>8.3f}{w:>12.1%}{s:>20.1%}")

imp = pd.Series(model.feature_importance("gain"), index=features)
print("\nTop drivers (LightGBM gain):")
print((imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_string())

test[["id", "date", "sales", "pred_seasonal_naive", "pred_ma28", "pred_lgbm"]] \
    .to_csv(f"forecast_{args.store}.csv", index=False)
