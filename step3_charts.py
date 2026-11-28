"""
Step 3: portfolio charts for the step-2 forecast comparison.

Reads forecast_step2_<store>.csv (the output of step2_horizons.py) and
saves two PNGs to charts/:
  a) daily_store_forecast.png — actual vs. forecast, store-total daily
     sales over the 28 test days.
  b) rmsse_by_week.png — RMSSE by forecast week (1-4), recomputed from
     the CSV with the same per-item scale (training-history variability)
     that step2_horizons.py uses, so the numbers match exactly.

Run:  python step3_charts.py --store CA_1
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = 28

# Fixed-order categorical slots from the project palette (light surface).
BLUE = "#2a78d6"
GREEN = "#008300"
MAGENTA = "#e87ba4"

INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=SECONDARY_INK)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def load_scale(store: str, data_dir: str) -> pd.Series:
    """Per-item RMSSE scale from training history, computed the same way
    step2_horizons.py computes it."""
    sales = pd.read_csv(f"{data_dir}/sales_train_evaluation.csv")
    sales = sales[sales.store_id == store]
    cal = pd.read_csv(f"{data_dir}/calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(f"{data_dir}/sell_prices.csv")
    prices = prices[prices.store_id == store]

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    df = sales.melt(id_vars=id_cols, var_name="d", value_name="sales")
    df = df.merge(cal, on="d", how="left")
    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df = df[df.sell_price.notna()].sort_values(["id", "date"]).reset_index(drop=True)

    last_day = df.date.max()
    test_start = last_day - pd.Timedelta(days=H - 1)
    hist = df[df.date < test_start]

    scale = hist.groupby("id").sales.apply(lambda s: np.mean(np.diff(s.values) ** 2))
    return scale.replace(0, np.nan)


def chart_daily_store_forecast(test: pd.DataFrame, out_dir: str):
    daily = test.groupby("date")[["sales", "pred_ma28", "pred_week_models"]].sum()

    fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)

    ax.plot(daily.index, daily["sales"], color=INK, linewidth=2.5, label="Actual")
    ax.plot(daily.index, daily["pred_ma28"], color=BLUE, linewidth=2, label="28-day average")
    ax.plot(daily.index, daily["pred_week_models"], color=GREEN, linewidth=2, label="LightGBM, 4 weekly")

    ax.set_title("CA_1 — Daily Store-Total Sales: Actual vs. Forecast (last 28 days)",
                 color=INK, fontsize=14, pad=14)
    ax.set_xlabel("Date", color=SECONDARY_INK)
    ax.set_ylabel("Units sold (store total)", color=SECONDARY_INK)
    ax.legend(loc="best", frameon=False, labelcolor=INK)
    fig.autofmt_xdate(rotation=30)

    fig.tight_layout()
    path = os.path.join(out_dir, "daily_store_forecast.png")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {path}")


def chart_rmsse_by_week(test: pd.DataFrame, scale: pd.Series, out_dir: str):
    methods = [("pred_ma28", "28-day average", BLUE),
               ("pred_single_28", "LightGBM, 1 model", GREEN),
               ("pred_week_models", "LightGBM, 4 weekly", MAGENTA)]
    weeks = [1, 2, 3, 4]

    values = {name: [] for _, name, _ in methods}
    for week in weeks:
        sub = test[(test.h > 7 * (week - 1)) & (test.h <= 7 * week)]
        for col, name, _ in methods:
            e = sub.assign(se=(sub.sales - sub[col]) ** 2).groupby("id").se.mean()
            joined = e.to_frame("se").join(scale.rename("scale"))
            rmsse = np.sqrt(joined.se / joined.scale).dropna().mean()
            values[name].append(rmsse)

    fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)

    x = np.arange(len(weeks))
    n = len(methods)
    width = 0.8 / n
    for i, (_, name, color) in enumerate(methods):
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, values[name], width=width * 0.9, color=color, label=name)
        ax.bar_label(bars, fmt="%.3f", padding=2, color=SECONDARY_INK, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Week {w}" for w in weeks], color=SECONDARY_INK)
    ax.set_title("CA_1 — RMSSE by Forecast Week", color=INK, fontsize=14, pad=14)
    ax.set_xlabel("Forecast week", color=SECONDARY_INK)
    ax.set_ylabel("RMSSE", color=SECONDARY_INK)
    ax.legend(loc="best", frameon=False, labelcolor=INK)

    fig.tight_layout()
    path = os.path.join(out_dir, "rmsse_by_week.png")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out-dir", default="charts")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    csv_path = f"forecast_step2_{args.store}.csv"
    test = pd.read_csv(csv_path, parse_dates=["date"])

    chart_daily_store_forecast(test, args.out_dir)

    scale = load_scale(args.store, args.data)
    chart_rmsse_by_week(test, scale, args.out_dir)


if __name__ == "__main__":
    main()
