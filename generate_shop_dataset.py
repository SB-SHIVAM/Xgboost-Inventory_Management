"""Generate a synthetic computer-shop sales + inventory dataset.

The simulation models true customer demand (daily staples, seasonal items, slow
movers, declining and trending products) and a human shopkeeper who sometimes
forgets to reorder, over-buys on supplier deals and mis-judges seasons. The
result is labelled data for training models that judge:

* REORDER_NOW - the item will run out before a new purchase could arrive.
* OVERSTOCK   - stock on hand + on order covers more than 90 days of demand
                (and is more than one pack).
* OK          - neither.

Outputs (in --output-dir):
  restock_training.csv  feature + label table for training the judge model
  current_stock.csv     latest product stock and model features
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DIWALI = {
    2022: "2022-10-24",
    2023: "2023-11-12",
    2024: "2024-11-01",
    2025: "2025-10-20",
    2026: "2026-11-08",
    2027: "2027-10-29",
}
WEEKDAY_FACTOR = np.array([0.95, 0.95, 1.0, 1.0, 1.1, 1.3, 0.65])  # Mon..Sun
OVERSTOCK_DAYS = 90
REVIEW_GAP_DAYS = 7
COVER_CAP_DAYS = 180

# itemID, name, category, unit_cost, price (INR), base units/day, pattern,
# seasons {season: amplitude}, lead_time_days, pack_size, extra
CATALOG = [
    # Daily staples: the items that hurt most when forgotten.
    (101, "USB Optical Mouse", "Accessories", 180, 349, 6.0, "daily_staple", {}, 3, 10, {}),
    (102, "Wireless Mouse", "Accessories", 350, 699, 4.0, "daily_staple", {"festive": 0.5}, 4, 10, {}),
    (103, "USB Keyboard", "Accessories", 300, 599, 3.0, "daily_staple", {"school": 0.4}, 4, 10, {}),
    (104, "HDMI Cable 1.5m", "Cables", 90, 249, 5.0, "daily_staple", {}, 3, 20, {}),
    (105, "USB-C Charging Cable", "Cables", 80, 199, 7.0, "daily_staple", {}, 3, 25, {}),
    (106, "32GB Pen Drive", "Storage", 220, 399, 6.0, "daily_staple", {"school": 0.8}, 5, 20, {}),
    (107, "64GB microSD Card", "Storage", 300, 549, 4.0, "daily_staple", {"festive": 0.4}, 5, 20, {}),
    (108, "Mouse Pad", "Accessories", 40, 149, 3.0, "daily_staple", {}, 4, 20, {}),
    (109, "LAN Cable Cat6 3m", "Cables", 60, 179, 3.0, "daily_staple", {}, 3, 20, {}),
    (110, "Universal Laptop Charger 65W", "Power", 650, 1199, 2.0, "daily_staple", {}, 5, 5, {}),
    (111, "CMOS Battery CR2032", "Components", 15, 49, 4.0, "daily_staple", {}, 4, 50, {}),
    (112, "Thermal Paste", "Components", 90, 249, 1.2, "regular", {"summer": 0.6}, 5, 10, {}),
    (113, "Screen Cleaning Kit", "Accessories", 60, 199, 2.0, "regular", {"festive": 0.5}, 4, 20, {}),
    (114, "Wired Earphones", "Audio", 150, 349, 4.0, "daily_staple", {}, 4, 20, {}),
    (115, "Surge Protector Extension", "Power", 250, 549, 2.5, "daily_staple", {"monsoon": 0.9}, 4, 10, {}),
    (116, "SATA Data Cable", "Cables", 25, 99, 2.0, "regular", {}, 4, 25, {}),
    (117, "Black Ink Cartridge", "Printing", 550, 899, 2.5, "daily_staple", {"fy_end": 0.8, "school": 0.5}, 5, 10, {}),
    # Regular / mid movers.
    (201, "Laptop Backpack", "Bags", 500, 1199, 1.2, "seasonal", {"school": 2.5, "festive": 0.6}, 7, 10, {}),
    (202, "1080p Webcam", "Peripherals", 900, 1799, 0.8, "seasonal", {"school": 1.8}, 7, 5, {}),
    (203, "Bluetooth Speaker", "Audio", 900, 1799, 0.8, "seasonal", {"festive": 2.5}, 7, 5, {}),
    (204, "Headset with Mic", "Audio", 600, 1299, 1.5, "regular", {"school": 0.8}, 6, 10, {}),
    (205, "1TB External HDD", "Storage", 3300, 4499, 0.8, "regular", {"festive": 0.6}, 6, 5, {}),
    (206, "500GB SATA SSD", "Storage", 2800, 3999, 1.0, "regular", {}, 6, 5, {}),
    (207, "8GB DDR4 RAM", "Components", 1300, 1999, 1.0, "regular", {}, 6, 5, {}),
    (208, "WiFi Router", "Networking", 1100, 1899, 0.8, "regular", {"school": 0.5}, 6, 5, {}),
    (209, "USB WiFi Adapter", "Networking", 350, 699, 1.0, "regular", {}, 5, 10, {}),
    (210, "Mechanical Gaming Keyboard", "Peripherals", 1800, 2999, 0.5, "seasonal", {"festive": 2.0}, 8, 5, {}),
    (211, "Gaming Mouse", "Peripherals", 900, 1599, 0.7, "seasonal", {"festive": 2.0}, 8, 5, {}),
    (212, "Laptop Cooling Pad", "Accessories", 450, 899, 0.6, "seasonal", {"summer": 3.5}, 7, 10, {}),
    (213, "UPS 600VA", "Power", 2300, 3299, 0.6, "seasonal", {"summer": 1.5, "monsoon": 2.0}, 7, 4, {}),
    (214, "24in IPS Monitor", "Monitors", 7500, 9499, 0.5, "seasonal", {"festive": 2.2, "fy_end": 0.8}, 10, 2, {}),
    (215, "Inkjet Printer", "Printing", 6500, 8499, 0.25, "seasonal", {"fy_end": 2.0, "school": 1.2}, 10, 2, {}),
    (216, "Laser Toner Cartridge", "Printing", 1800, 2799, 0.6, "seasonal", {"fy_end": 2.5}, 7, 5, {}),
    # High-value seasonal.
    (301, "Budget Laptop i3", "Laptops", 28000, 33999, 0.6, "seasonal", {"school": 2.5, "festive": 2.5}, 10, 2, {}),
    (302, "Mid Laptop i5", "Laptops", 45000, 52999, 0.4, "seasonal", {"school": 2.0, "festive": 2.8}, 10, 2, {}),
    (303, "Gaming Laptop", "Laptops", 72000, 84999, 0.08, "seasonal", {"festive": 4.0}, 14, 1, {}),
    (304, "Assembled Desktop PC", "Desktops", 30000, 36999, 0.25, "seasonal", {"fy_end": 3.0, "school": 1.0}, 7, 1, {}),
    (305, "Android Tablet", "Tablets", 12000, 14999, 0.25, "seasonal", {"festive": 3.0, "school": 1.0}, 10, 2, {}),
    # Slow / intermittent, expensive to over-buy.
    (401, "RTX 4070 Graphics Card", "Components", 52000, 59999, 0.03, "slow_mover", {"festive": 1.0}, 14, 1, {}),
    (402, "27in 4K Monitor", "Monitors", 24000, 28999, 0.04, "slow_mover", {}, 14, 1, {}),
    (403, "850W Modular PSU", "Components", 8000, 10499, 0.04, "slow_mover", {}, 10, 1, {}),
    (404, "2-Bay NAS", "Storage", 18000, 22999, 0.02, "slow_mover", {"fy_end": 1.0}, 14, 1, {}),
    (405, "Graphics Drawing Tablet", "Peripherals", 4000, 5499, 0.05, "slow_mover", {"school": 1.0}, 10, 1, {}),
    (406, "Office Projector", "Peripherals", 25000, 30999, 0.02, "slow_mover", {"fy_end": 1.5}, 14, 1, {}),
    # Declining: the classic dead-stock trap.
    (501, "External DVD Writer", "Storage", 1100, 1699, 0.5, "declining", {}, 7, 5, {"half_life_years": 0.9}),
    (502, "VGA Cable", "Cables", 70, 199, 1.5, "declining", {}, 4, 20, {"half_life_years": 1.0}),
    (503, "16GB Pen Drive", "Storage", 180, 299, 3.0, "declining", {"school": 0.5}, 5, 20, {"half_life_years": 0.8}),
    (504, "4GB DDR3 RAM", "Components", 900, 1499, 0.6, "declining", {}, 6, 5, {"half_life_years": 1.0}),
    # Trending: new products whose demand ramps up after launch.
    (601, "USB-C 7-in-1 Hub", "Accessories", 1200, 2199, 1.5, "trending", {"festive": 0.6}, 7, 5, {"launch": "2023-06-01"}),
    (602, "WiFi 6 Router", "Networking", 2500, 3799, 0.8, "trending", {}, 7, 4, {"launch": "2023-09-01"}),
    (603, "1TB NVMe Gen4 SSD", "Storage", 4200, 5999, 1.2, "trending", {"festive": 0.6}, 7, 5, {"launch": "2023-04-01"}),
    (604, "TWS Wireless Earbuds", "Audio", 900, 1799, 2.5, "trending", {"festive": 1.5}, 6, 10, {"launch": "2023-03-01"}),
    (605, "65W GaN Type-C Charger", "Power", 900, 1599, 2.0, "trending", {}, 6, 10, {"launch": "2024-01-01"}),
]

SEASONS = {
    # season: (month, day of peak, spread in days)
    "school": (6, 25, 22),
    "fy_end": (3, 22, 9),
    "summer": (5, 10, 25),
    "monsoon": (7, 25, 30),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    return parser.parse_args()


def annual_bump(dates: pd.DatetimeIndex, centers: list[pd.Timestamp], sd: float) -> np.ndarray:
    day_numbers = dates.values.astype("datetime64[D]").astype(np.int64)
    bump = np.zeros(len(dates))
    for center in centers:
        delta = day_numbers - np.datetime64(center.date(), "D").astype(np.int64)
        bump += np.exp(-0.5 * (delta / sd) ** 2)
    return bump


def season_curves(dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    years = range(dates[0].year - 1, dates[-1].year + 2)
    curves = {
        name: annual_bump(dates, [pd.Timestamp(y, m, d) for y in years], sd)
        for name, (m, d, sd) in SEASONS.items()
    }
    diwali = [pd.Timestamp(DIWALI[y]) - pd.Timedelta(days=7) for y in years if y in DIWALI]
    curves["festive"] = annual_bump(dates, diwali, 12)
    curves["year_end"] = annual_bump(dates, [pd.Timestamp(y, 12, 28) for y in years], 7)
    return curves


def days_to_next_diwali(dates: pd.DatetimeIndex) -> np.ndarray:
    diwalis = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in DIWALI.values()))
    idx = diwalis.searchsorted(dates)
    return (diwalis[idx] - dates).days.to_numpy()


def true_demand_mean(product: tuple, dates: pd.DatetimeIndex, curves: dict, footfall: np.ndarray) -> np.ndarray:
    _, _, _, _, _, base, pattern, seasons, _, _, extra = product
    years = (dates - dates[0]).days.to_numpy() / 365.25
    mult = 1.0 + 0.15 * curves["year_end"]
    for name, amp in seasons.items():
        mult = mult + amp * curves[name]
    mu = base * mult * WEEKDAY_FACTOR[dates.day_of_week] * footfall * (1.08 ** years)
    if pattern == "declining":
        mu = mu * 0.5 ** (years / extra["half_life_years"])
    if pattern == "trending":
        since = (dates - pd.Timestamp(extra["launch"])).days.to_numpy()
        mu = np.where(since < 0, 0.0, mu * (0.1 + 0.9 / (1 + np.exp(-(since - 180) / 60))))
    return mu


def simulate_item(product, dates, mu, closed, curves, diwali_gap, rng) -> dict[str, np.ndarray]:
    _, _, _, cost, price, base, pattern, seasons, lead, pack, extra = product
    t_count = len(dates)
    k = 1.0 if pattern == "slow_mover" else 2.5
    demand = rng.negative_binomial(k, k / (k + np.maximum(mu, 1e-9))).astype(np.int64)

    bulk = (rng.random(t_count) < (0.004 if base >= 1 else 0.0015)) & (mu > 0)
    demand = demand + bulk * np.ceil(base * rng.uniform(5, 15, t_count) + 2).astype(np.int64)
    demand[closed] = 0
    bulk &= ~closed

    launch = pd.Timestamp(extra.get("launch", dates[0]))
    listed = np.asarray(dates >= launch)
    staple = pattern in ("daily_staple", "regular")
    review_days = (0, 3) if staple else (0,)
    cover_days = 14 if staple else 21
    p_skip = 0.15 if staple else 0.10
    weekdays = dates.day_of_week.to_numpy()
    months = dates.month.to_numpy()
    years = dates.year.to_numpy()

    stock = int(np.ceil(base * 20 / pack) * pack) if listed[0] else 0
    pipeline: dict[int, int] = {}
    forget_until = -1
    prestock = {
        (y, s): rng.uniform(0.8, 4.0)
        for y in range(dates[0].year, dates[-1].year + 1)
        for s in ("festive", "school")
    }

    cols = {
        name: np.zeros(t_count, dtype=np.int64)
        for name in (
            "opening_stock", "received_qty", "true_demand", "units_sold",
            "lost_sales", "closing_stock", "on_order_qty", "purchase_qty",
        )
    }
    flags = {
        name: np.zeros(t_count, dtype=bool)
        for name in ("shopkeeper_forgot", "supplier_deal", "bulk_order")
    }
    purchase_cost = np.zeros(t_count)
    discount = 0.06 * np.minimum(1.0, curves["festive"]) if "festive" in seasons else 0.0
    sale_price = np.round(price * (1 - discount) * rng.uniform(0.98, 1.02, t_count), 2)

    for t in range(t_count):
        if listed[t] and t > 0 and not listed[t - 1]:
            stock += pack * 2  # opening stock at launch
        cols["opening_stock"][t] = stock
        arrived = pipeline.pop(t, 0)
        stock += arrived
        cols["received_qty"][t] = arrived

        d = int(demand[t]) if listed[t] else 0
        sold = min(stock, d)
        stock -= sold
        cols["true_demand"][t] = d
        cols["units_sold"][t] = sold
        cols["lost_sales"][t] = d - sold

        if listed[t] and not closed[t] and t > forget_until and rng.random() < (0.006 if staple else 0.004):
            forget_until = t + int(rng.integers(5, 26))
        forgetting = t <= forget_until
        flags["shopkeeper_forgot"][t] = forgetting and listed[t]

        qty, deal = 0, False
        if listed[t] and not closed[t] and not forgetting and weekdays[t] in review_days:
            if rng.random() < p_skip:
                flags["shopkeeper_forgot"][t] = True
            else:
                est = float(cols["units_sold"][max(0, t - 27): t + 1].mean())
                position = stock + sum(pipeline.values())
                horizon = lead + REVIEW_GAP_DAYS
                factor = 1.0
                if "festive" in seasons and 10 <= diwali_gap[t] <= 40:
                    factor = prestock[(years[t], "festive")]
                if "school" in seasons and months[t] in (5, 6):
                    factor = prestock[(years[t], "school")]
                if position <= 0:
                    qty = pack * max(1, int(np.ceil(est * (horizon + cover_days) * factor / pack)))
                elif position <= est * horizon * 1.2 * factor:
                    target = est * (horizon + cover_days) * factor
                    qty = int(np.ceil(max(target - position, pack) / pack) * pack)
                if pattern != "daily_staple" and rng.random() < 0.025 / len(review_days):
                    deal = True
                    qty += max(
                        pack * int(rng.integers(2, 6)),
                        int(np.ceil(est * rng.uniform(60, 150) / pack) * pack),
                    )
        if qty > 0:
            delay = lead + int(rng.integers(0, 3))
            if rng.random() < 0.05:
                delay += int(rng.integers(5, 11))
            if t + delay < t_count:
                pipeline[t + delay] = pipeline.get(t + delay, 0) + qty
            purchase_cost[t] = round(cost * (0.88 if deal else 1.0) * rng.uniform(0.97, 1.03), 2)
        cols["purchase_qty"][t] = qty
        flags["supplier_deal"][t] = deal
        cols["closing_stock"][t] = stock
        cols["on_order_qty"][t] = sum(pipeline.values())

    flags["bulk_order"] = bulk & listed
    return {**cols, **flags, "purchase_unit_cost": purchase_cost, "sales_price": sale_price, "is_listed": listed}


def past_sum(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0], np.cumsum(x)])
    idx = np.arange(len(x)) + 1
    return cs[idx] - cs[np.maximum(idx - w, 0)]


def future_sum(x: np.ndarray, h: int) -> np.ndarray:
    cs = np.concatenate([[0], np.cumsum(x)])
    idx = np.arange(len(x)) + 1
    out = (cs[np.minimum(idx + h, len(x))] - cs[idx]).astype(float)
    out[idx + h > len(x)] = np.nan
    return out


def build_training_rows(product, dates, sim, curves, diwali_gap) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (labelled training rows, feature rows for every listed day)."""
    item_id, name, category, cost, price, _, pattern, _, lead, pack, _ = product
    sold = sim["units_sold"].astype(float)
    demand = sim["true_demand"].astype(float)
    closing = sim["closing_stock"]
    position = closing + sim["on_order_qty"]
    t_count = len(dates)
    t_idx = np.arange(t_count)

    mean_28 = past_sum(sold, 28) / 28
    mean_7 = past_sum(sold, 7) / 7
    sq_28 = past_sum(sold**2, 28) / 28
    sold_idx = pd.Series(np.where(sold > 0, t_idx, np.nan)).ffill().to_numpy()
    recv_idx = pd.Series(np.where(sim["received_qty"] > 0, t_idx, np.nan)).ffill().to_numpy()
    last_year = np.full(t_count, np.nan)
    last_year[364:] = future_sum(sold, 28)[: t_count - 364]

    horizon = lead + REVIEW_GAP_DAYS
    demand_h = future_sum(demand, horizon)
    cs = np.concatenate([[0], np.cumsum(demand)])
    first_short = np.searchsorted(cs, cs[t_idx + 1] + position, side="right")
    cover_true = np.minimum(first_short - (t_idx + 1), COVER_CAP_DAYS + 1).astype(float)
    # Unknown when the series ends before stock ran out and before the cap was reached.
    cover_true[(first_short > t_count) & (t_idx + COVER_CAP_DAYS >= t_count)] = np.nan

    will_stockout = np.where(np.isnan(demand_h), np.nan, (demand_h > position).astype(float))
    # Holding a single pack (e.g. one display unit) is never counted as overstock.
    overstock = np.where(
        np.isnan(cover_true),
        np.nan,
        ((cover_true > OVERSTOCK_DAYS) & (position > pack)).astype(float),
    )
    action = np.where(will_stockout == 1, "REORDER_NOW", np.where(overstock == 1, "OVERSTOCK", "OK"))
    need = future_sum(demand, horizon + 14) * 1.1 - position
    rec_qty = np.where(will_stockout == 1, np.ceil(np.maximum(need, 0) / pack) * pack, 0)

    frame = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "itemID": item_id,
        "product_name": name,
        "category": category,
        "demand_pattern": pattern,
        "unit_cost": cost,
        "sales_price": sim["sales_price"],
        "margin_pct": round((price - cost) / price, 3),
        "lead_time_days": lead,
        "pack_size": pack,
        "day_of_week": dates.day_of_week,
        "month": dates.month,
        "day_of_year": dates.day_of_year,
        "days_to_diwali": diwali_gap,
        "school_season_index": curves["school"].round(3),
        "fy_end_index": curves["fy_end"].round(3),
        "summer_index": curves["summer"].round(3),
        "monsoon_index": curves["monsoon"].round(3),
        "festive_index": curves["festive"].round(3),
        "stock_on_hand": closing,
        "on_order_qty": sim["on_order_qty"],
        "stock_position": position,
        "stock_value": position * cost,
        "sold_today": sold,
        "sold_7d": past_sum(sold, 7),
        "sold_28d": past_sum(sold, 28),
        "sold_90d": past_sum(sold, 90),
        "sold_365d": past_sum(sold, 365),
        "sold_std_28d": np.sqrt(np.maximum(sq_28 - mean_28**2, 0)).round(3),
        "trend_7_vs_28": np.where(mean_28 > 0, mean_7 / np.maximum(mean_28, 1e-9), np.nan).round(3),
        "zero_sale_days_28d": past_sum((sold == 0).astype(float), 28),
        "stockout_days_28d": past_sum((closing == 0).astype(float), 28),
        "days_since_last_sale": t_idx - sold_idx,
        "days_since_last_receipt": t_idx - recv_idx,
        "sold_next_28d_last_year": last_year,
        "est_days_of_cover": np.minimum(position / np.maximum(mean_28, 1e-3), 999).round(1),
        # Labels use future information: never feed them to the model as features.
        "label_demand_next_7d": future_sum(demand, 7),
        "label_demand_next_30d": future_sum(demand, 30),
        "label_demand_lead_plus_review": demand_h,
        "label_true_days_of_cover": cover_true,
        "label_will_stockout": will_stockout,
        "label_overstock": overstock,
        "label_action": action,
        "label_recommended_order_qty": rec_qty,
        "label_lost_sales_next_30d": future_sum(sim["lost_sales"].astype(float), 30),
    })
    usable = sim["is_listed"] & (t_idx >= 28)
    keep = usable & (t_idx + COVER_CAP_DAYS < t_count)
    feature_cols = [c for c in frame.columns if not c.startswith("label_")]
    return frame[keep], frame.loc[usable, feature_cols]


def build_orders(daily: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    sales = daily.loc[daily["units_sold"] > 0, ["date", "itemID", "units_sold", "bulk_order", "sales_price"]]
    lines = []
    for date, item, units, is_bulk, price in sales.itertuples(index=False):
        remaining = int(units)
        if is_bulk:
            bulk_qty = max(1, int(remaining * 0.7))
            lines.append((date, item, bulk_qty, price))
            remaining -= bulk_qty
        while remaining > 0:
            qty = min(remaining, int(rng.choice([1, 1, 1, 1, 1, 2, 2, 3])))
            lines.append((date, item, qty, price))
            remaining -= qty
    lines_df = pd.DataFrame(lines, columns=["date", "itemID", "order", "salesPrice"])

    out = []
    next_id = 1_000_001
    for date, group in lines_df.groupby("date", sort=True):
        group = group.sample(frac=1, random_state=int(rng.integers(1 << 31)))
        sizes = []
        while sum(sizes) < len(group):
            sizes.append(int(rng.choice([1, 1, 1, 2, 2, 3])))
        basket = np.repeat(np.arange(len(sizes)), sizes)[: len(group)]
        seconds = np.sort(rng.integers(10 * 3600, 20 * 3600 + 1800, len(sizes)))
        stamp = pd.Timestamp(date) + pd.to_timedelta(seconds[basket], unit="s")
        out.append(group.assign(time=stamp, transactID=next_id + basket))
        next_id += len(sizes)
    orders = pd.concat(out).sort_values(["time", "transactID"])
    orders["time"] = orders["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return orders[["time", "transactID", "itemID", "order", "salesPrice"]]


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    dates = pd.date_range(args.start, args.end, freq="D")
    curves = season_curves(dates)
    diwali_gap = days_to_next_diwali(dates)
    closed = np.isin(dates.strftime("%Y-%m-%d"), list(DIWALI.values()))
    footfall = rng.lognormal(0, 0.15, len(dates))

    training_frames, feature_frames = [], []
    for product in CATALOG:
        mu = true_demand_mean(product, dates, curves, footfall)
        sim = simulate_item(product, dates, mu, closed, curves, diwali_gap, rng)
        labelled, all_days = build_training_rows(product, dates, sim, curves, diwali_gap)
        training_frames.append(labelled)
        feature_frames.append(all_days)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    products = pd.DataFrame([
        {
            "itemID": p[0], "product_name": p[1], "category": p[2],
            "unit_cost": p[3], "list_price": p[4], "base_daily_demand": p[5],
            "demand_pattern": p[6],
            "peak_seasons": ";".join(
                k for k, v in sorted(p[7].items(), key=lambda kv: -kv[1]) if v >= 1.0
            ) or "none",
            "lead_time_days": p[8], "pack_size": p[9],
            "launch_date": p[10].get("launch", ""),
        }
        for p in CATALOG
    ])
    training = pd.concat(training_frames, ignore_index=True)
    training.to_csv(args.output_dir / "restock_training.csv", index=False)
    features = pd.concat(feature_frames, ignore_index=True)
    latest = features[features["date"] == dates[-1].strftime("%Y-%m-%d")]
    latest = latest.merge(products[["itemID", "peak_seasons"]], on="itemID", validate="one_to_one")
    latest.to_csv(args.output_dir / "current_stock.csv", index=False)

    print(f"products: {len(products)}  days: {len(dates)}  training rows: {len(training):,}")
    print(training["label_action"].value_counts(normalize=True).round(3).to_string())
    print(training.groupby("demand_pattern")["label_action"].value_counts(normalize=True).unstack().round(2).to_string())
    print(f"Files written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
