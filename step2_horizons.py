"""
Step 2: one model per forecast week, so near days can use fresher data.

Step 1 used one model whose newest input was 28 days old, because it had to
forecast day 28 too. Here we train 4 models:
  week 1 (days 1-7)   -> may use sales from 7+ days ago
  week 2 (days 8-14)  -> 14+ days ago
  week 3 (days 15-21) -> 21+ days ago
  week 4 (days 22-28) -> 28+ days ago   (same as the step-1 model)
Everything else — data, baselines, metrics — matches step 1, so results compare directly.

Run:  python step2_horizons.py --store CA_1
"""
import argparse
import numpy as np
import pandas as pd
import lightgbm as lgb

H = 28

p = argparse.ArgumentParser()
p.add_argument("--store", default="CA_1")
p.add_argument("--data", default="data")
args = p.parse_args()

# ---------- 1. Load (same as step 1) ----------
sales = pd.read_csv(f"{args.data}/sales_train_evaluation.csv")
sales = sales[sales.store_id == args.store]
cal = pd.read_csv(f"{args.data}/calendar.csv", parse_dates=["date"])
prices = pd.read_csv(f"{args.data}/sell_prices.csv")
prices = prices[prices.store_id == args.store]

id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
df = sales.melt(id_vars=id_cols, var_name="d", value_name="sales")
df = df.merge(cal, on="d", how="left")
df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
df = df[df.sell_price.notna()].sort_values(["id", "date"]).reset_index(drop=True)
state = df.state_id.iloc[0]

last_day = df.date.max()
test_start = last_day - pd.Timedelta(days=H - 1)
is_test = (df.date >= test_start).values
df["h"] = np.where(is_test, (df.date - test_start).dt.days + 1, 0)   # horizon day 1..28
print(f"Store {args.store}: {df.id.nunique():,} items, "
      f"{df.date.min().date()} to {last_day.date()}, test = last {H} days\n")

# ---------- 2. Features that don't depend on the horizon ----------
df["price_rel"] = df.sell_price / df.groupby("id").sell_price.transform("mean")
df["price_chg"] = df.sell_price / df.groupby("id").sell_price.shift(7) - 1
df["dow"] = df.date.dt.day_of_week
df["dom"] = df.date.dt.day
df["month"] = df.date.dt.month
df["snap"] = df[f"snap_{state}"]
df["event"] = df.event_name_1.notna().astype(int)
for c in ["item_id", "dept_id", "cat_id", "event_type_1"]:
    df[c] = df[c].astype("category")
static = ["sell_price", "price_rel", "price_chg", "dow", "dom", "month", "snap",
          "event", "event_type_1", "item_id", "dept_id", "cat_id"]

def lag_features(min_lag):
    """Lags and rolling stats whose newest input is `min_lag` days old."""
    g = df.groupby("id")["sales"]
    out = pd.DataFrame(index=df.index)
    for k in range(5):                                   # min_lag, +7, +14, +21, +28
        out[f"lag_{k}"] = g.shift(min_lag + 7 * k)
    out["lag_364"] = g.shift(364)
    base = g.shift(min_lag)
    bg = base.groupby(df["id"])
    for w in [7, 28, 56]:
        out[f"rmean_{w}"] = bg.transform(lambda s: s.rolling(w).mean())
    out["rstd_28"] = bg.transform(lambda s: s.rolling(28).std())
    return out

params = dict(objective="tweedie", tweedie_variance_power=1.1, learning_rate=0.05,
              num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=0.1, verbose=-1, seed=0)

# ---------- 3. Train one model per week ----------
df["pred_week_models"] = np.nan
df["pred_single_28"] = np.nan
for week in [1, 2, 3, 4]:
    min_lag = 7 * week
    X = pd.concat([lag_features(min_lag), df[static]], axis=1)
    feats = list(X.columns)
    train = (~is_test) & X["lag_4"].notna().values
    # early-stopping set: the last 28 days before the test window
    val = train & (df.date > test_start - pd.Timedelta(days=H + 1)).values
    tr = train & ~val
    model = lgb.train(params, lgb.Dataset(X[tr], df.sales[tr]), num_boost_round=1500,
                      valid_sets=[lgb.Dataset(X[val], df.sales[val])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    rows = is_test & (df.h > 7 * (week - 1)).values & (df.h <= 7 * week).values
    df.loc[rows, "pred_week_models"] = model.predict(X[rows], num_iteration=model.best_iteration)
    if week == 4:                                        # step-1 style: one model for all 28 days
        df.loc[is_test, "pred_single_28"] = model.predict(X[is_test], num_iteration=model.best_iteration)
    print(f"  week {week} model trained (newest input {min_lag} days old, "
          f"{model.best_iteration} trees)")

# ---------- 4. Baselines (same as step 1) ----------
test = df[is_test].copy()
hist = df[~is_test]
lw = hist[hist.date > hist.date.max() - pd.Timedelta(days=7)].set_index(["id", "dow"]).sales
test["pred_seasonal_naive"] = [lw.get((i, d), 0) for i, d in zip(test.id, test.dow)]
ma28 = hist[hist.date > hist.date.max() - pd.Timedelta(days=28)].groupby("id").sales.mean()
test["pred_ma28"] = test.id.map(ma28).fillna(0)

# ---------- 5. Score (same metrics as step 1) ----------
scale = hist.groupby("id").sales.apply(lambda s: np.mean(np.diff(s.values) ** 2)).replace(0, np.nan)

def score(col, t=test):
    e = t.assign(se=(t.sales - t[col]) ** 2).groupby("id").se.mean()
    rmsse = np.sqrt(e / scale).dropna().mean()
    wape = (t.sales - t[col]).abs().sum() / t.sales.sum()
    daily = t.groupby("date")[["sales", col]].sum()
    store_err = (daily.sales - daily[col]).abs().sum() / daily.sales.sum()
    return rmsse, wape, store_err

methods = [("pred_seasonal_naive", "Same day last week"), ("pred_ma28", "28-day average"),
           ("pred_single_28", "LightGBM, 1 model"), ("pred_week_models", "LightGBM, 4 weekly")]
print(f"\n{'Method':<24}{'RMSSE':>8}{'Item WAPE':>12}{'Store-total error':>20}")
for col, name in methods:
    r, w, s = score(col)
    print(f"{name:<24}{r:>8.3f}{w:>12.1%}{s:>20.1%}")

# Where does the gain come from? RMSSE by forecast week
print("\nRMSSE by forecast week:")
print(f"{'Week':<8}" + "".join(f"{n:>22}" for _, n in methods[1:]))
for week in [1, 2, 3, 4]:
    t = test[(test.h > 7 * (week - 1)) & (test.h <= 7 * week)]
    print(f"{week:<8}" + "".join(f"{score(c, t)[0]:>22.3f}" for c, _ in methods[1:]))

test[["id", "date", "h", "sales"] + [c for c, _ in methods]] \
    .to_csv(f"forecast_step2_{args.store}.csv", index=False)
