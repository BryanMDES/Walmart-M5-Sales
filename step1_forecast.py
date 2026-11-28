"""
M5 demand forecasting, step 1: single-store baseline comparison.

Loads one Walmart store from data/, builds a feature frame with all lags
>= 28 days (so the model never needs data from inside the 28-day forecast
gap), and compares three forecasters on the last 28 days of history:

  1. same-day-last-week  (seasonal naive, shift(7))
  2. 28-day moving average (trailing rolling mean)
  3. LightGBM, Tweedie objective, single global model across all items
     in the store

The two naive benchmarks are recomputed day-by-day from actuals (a
weekly-update cadence), while the LightGBM model is trained to forecast
the full 28-day horizon from a single origin with no mid-horizon
updates. That is an intentional, realistic handicap for the ML model:
it is scored against naive methods that get to see more recent data.

Scoring: RMSSE (per item, M5 definition, scale = in-sample one-step
naive MSE over the item's training history), item WAPE (per item,
mean), and store-total error (aggregate bias % across all items and
all 28 test days).
"""

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

HORIZON = 28
STATE_SNAP_COL = {"CA": "snap_CA", "TX": "snap_TX", "WI": "snap_WI"}


def load_data(data_dir: str, store: str):
    calendar = pd.read_csv(f"{data_dir}/calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(f"{data_dir}/sell_prices.csv")
    sales = pd.read_csv(f"{data_dir}/sales_train_evaluation.csv")
    sales = sales[sales["store_id"] == store].reset_index(drop=True)
    if sales.empty:
        raise ValueError(f"No rows found for store '{store}'")
    return calendar, prices, sales


def melt_to_long(sales: pd.DataFrame) -> pd.DataFrame:
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    d_cols = [c for c in sales.columns if c.startswith("d_")]
    long_df = sales.melt(
        id_vars=id_cols, value_vars=d_cols, var_name="d", value_name="sales"
    )
    long_df["sales"] = long_df["sales"].astype("float32")
    return long_df


def attach_calendar_and_price(
    long_df: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame
) -> pd.DataFrame:
    df = long_df.merge(calendar, on="d", how="left")
    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")

    state = df["state_id"].iloc[0]
    snap_col = STATE_SNAP_COL[state]
    df["snap"] = df[snap_col]

    df = df.sort_values(["item_id", "date"]).reset_index(drop=True)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    g = df.groupby("item_id")["sales"]

    # Lag features, all >= 28 days: weekly multiples starting at the horizon.
    for lag in (28, 35, 42, 49):
        df[f"lag_{lag}"] = g.shift(lag)

    # Rolling stats computed on the lag-28 shifted series, so the window
    # itself never reaches inside the 28-day forecast gap.
    base = g.shift(28)
    df["roll_mean_28_7"] = base.groupby(df["item_id"]).rolling(7).mean().reset_index(drop=True)
    df["roll_mean_28_28"] = base.groupby(df["item_id"]).rolling(28).mean().reset_index(drop=True)
    df["roll_std_28_28"] = base.groupby(df["item_id"]).rolling(28).std().reset_index(drop=True)

    # Price: current sell_price is assumed known in advance (merchandising
    # sets prices ahead of time), but price *momentum* still respects the
    # 28-day embargo.
    price_lag28 = df.groupby("item_id")["sell_price"].shift(28)
    df["price_change_28"] = np.where(
        price_lag28 > 0, df["sell_price"] / price_lag28 - 1, 0.0
    )

    # Calendar features.
    df["has_event_1"] = df["event_name_1"].notna().astype("int8")
    df["has_event_2"] = df["event_name_2"].notna().astype("int8")
    df["is_weekend"] = df["wday"].isin([1, 2]).astype("int8")

    cat_cols = ["item_id", "dept_id", "cat_id", "wday", "month", "event_type_1", "event_type_2"]
    for c in cat_cols:
        df[c] = df[c].astype("category")

    return df


FEATURE_COLS = [
    "lag_28", "lag_35", "lag_42", "lag_49",
    "roll_mean_28_7", "roll_mean_28_28", "roll_std_28_28",
    "sell_price", "price_change_28",
    "wday", "month", "year", "snap",
    "has_event_1", "has_event_2", "is_weekend",
    "item_id", "dept_id", "cat_id", "event_type_1", "event_type_2",
]
CAT_FEATURES = ["item_id", "dept_id", "cat_id", "wday", "month", "event_type_1", "event_type_2"]


def train_lgbm(train_feat: pd.DataFrame, valid_feat: pd.DataFrame):
    params = {
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "verbosity": -1,
        "seed": 0,
    }
    train_set = lgb.Dataset(
        train_feat[FEATURE_COLS], label=train_feat["sales"], categorical_feature=CAT_FEATURES
    )
    valid_set = lgb.Dataset(
        valid_feat[FEATURE_COLS], label=valid_feat["sales"], categorical_feature=CAT_FEATURES,
        reference=train_set,
    )
    model = lgb.train(
        params,
        train_set,
        num_boost_round=2000,
        valid_sets=[valid_set],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    return model


def naive_same_day_last_week(full_df: pd.DataFrame) -> pd.Series:
    return full_df.groupby("item_id")["sales"].shift(7)


def naive_moving_average_28(full_df: pd.DataFrame) -> pd.Series:
    shifted = full_df.groupby("item_id")["sales"].shift(1)
    return shifted.groupby(full_df["item_id"]).rolling(28).mean().reset_index(drop=True)


def rmsse_scale(train_actuals: pd.Series) -> float:
    diffs = train_actuals.diff().dropna()
    if len(diffs) == 0:
        return np.nan
    return np.sqrt((diffs ** 2).mean())


def score_model(test_df: pd.DataFrame, pred_col: str, full_df: pd.DataFrame, train_end_date) -> dict:
    rmsse_vals, wape_vals = [], []
    for item_id, grp in test_df.groupby("item_id"):
        y = grp["sales"].to_numpy()
        yhat = grp[pred_col].to_numpy()
        if np.isnan(yhat).any():
            continue

        train_actuals = full_df[(full_df["item_id"] == item_id) & (full_df["date"] <= train_end_date)]["sales"]
        scale = rmsse_scale(train_actuals)
        if scale and scale > 0:
            rmse = np.sqrt(np.mean((y - yhat) ** 2))
            rmsse_vals.append(rmse / scale)

        denom = np.abs(y).sum()
        if denom > 0:
            wape_vals.append(np.abs(y - yhat).sum() / denom)

    total_actual = test_df["sales"].sum()
    total_pred = test_df[pred_col].sum()
    store_total_error_pct = (total_pred - total_actual) / total_actual * 100 if total_actual > 0 else np.nan

    return {
        "RMSSE (mean)": np.mean(rmsse_vals),
        "Item WAPE (mean)": np.mean(wape_vals),
        "Store Total Error %": store_total_error_pct,
    }


def main():
    parser = argparse.ArgumentParser(description="M5 single-store forecast comparison")
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    print(f"Loading store {args.store} ...")
    calendar, prices, sales = load_data(args.data_dir, args.store)

    long_df = melt_to_long(sales)
    full_df = attach_calendar_and_price(long_df, calendar, prices)

    full_df["naive_lw"] = naive_same_day_last_week(full_df)
    full_df["naive_ma28"] = naive_moving_average_28(full_df)

    feat_df = build_features(full_df)

    dates = sorted(feat_df["date"].unique())
    test_dates = set(dates[-HORIZON:])
    train_end_date = dates[-HORIZON - 1]
    valid_dates = set(dates[-2 * HORIZON:-HORIZON])

    model_ready = feat_df.dropna(subset=["lag_49", "roll_std_28_28"])

    train_feat = model_ready[~model_ready["date"].isin(test_dates | valid_dates)]
    valid_feat = model_ready[model_ready["date"].isin(valid_dates)]
    test_feat = model_ready[model_ready["date"].isin(test_dates)].copy()

    print(f"Train rows: {len(train_feat):,} | Valid rows: {len(valid_feat):,} | Test rows: {len(test_feat):,}")

    print("Training LightGBM (Tweedie)...")
    model = train_lgbm(train_feat, valid_feat)
    test_feat["pred_lgbm"] = np.clip(model.predict(test_feat[FEATURE_COLS]), 0, None)

    test_full = full_df[full_df["date"].isin(test_dates)][
        ["item_id", "date", "sales", "naive_lw", "naive_ma28"]
    ].merge(
        test_feat[["item_id", "date", "pred_lgbm"]], on=["item_id", "date"], how="left"
    )

    results = {
        "same-day-last-week": score_model(test_full, "naive_lw", full_df, train_end_date),
        "28-day moving average": score_model(test_full, "naive_ma28", full_df, train_end_date),
        "LightGBM Tweedie": score_model(test_full, "pred_lgbm", full_df, train_end_date),
    }

    results_df = pd.DataFrame(results).T
    results_df.index.name = "Model"

    print(f"\nResults for store {args.store}, last {HORIZON} days:\n")
    print(results_df.round(4).to_string())


if __name__ == "__main__":
    main()
