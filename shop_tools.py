"""Tools that answer shop questions using the trained restock judge model."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

CLASSES = ["OK", "OVERSTOCK", "REORDER_NOW"]
CATEGORICAL = ("category", "demand_pattern")
SEASON_PEAKS = {"school": (6, 25), "fy_end": (3, 22), "summer": (5, 10), "monsoon": (7, 25)}
SEASON_NAMES = {
    "festive": "Diwali festive season",
    "school": "school/college admissions",
    "fy_end": "financial-year end",
    "summer": "summer",
    "monsoon": "monsoon",
}
DIWALI = ["2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08", "2027-10-29"]
READABLE = {
    "est_days_of_cover": "days of stock left at recent sales rate",
    "stock_position": "stock on hand + on order",
    "stock_on_hand": "stock on hand",
    "on_order_qty": "units already on order",
    "stock_value": "value of stock held (INR)",
    "stockout_days_28d": "days out of stock in last 28 days",
    "sold_today": "units sold today",
    "sold_7d": "units sold last 7 days",
    "sold_28d": "units sold last 28 days",
    "sold_90d": "units sold last 90 days",
    "sold_365d": "units sold last 365 days",
    "sold_std_28d": "day-to-day sales variability",
    "sold_next_28d_last_year": "units sold in the next 28 days last year",
    "trend_7_vs_28": "last-7-day vs 28-day sales trend",
    "days_since_last_sale": "days since last sale",
    "days_since_last_receipt": "days since last delivery",
    "zero_sale_days_28d": "days with no sales in last 28 days",
    "lead_time_days": "supplier lead time (days)",
    "days_to_diwali": "days to Diwali",
    "festive_index": "festive-season strength",
    "school_season_index": "school-season strength",
    "fy_end_index": "financial-year-end strength",
    "summer_index": "summer strength",
    "monsoon_index": "monsoon strength",
    "demand_pattern": "demand type",
    "pack_size": "pack size",
}

TOOL_DESCRIPTIONS = {
    "reorder_now": "which items will run out and must be ordered now",
    "overstock": "items with too much stock, slow/dead stock, money tied up in stock",
    "item_status": "decision and reasons for ONE product (set item)",
    "shop_summary": "overall stock status and recent stockouts",
    "seasonal_outlook": "upcoming seasons (Diwali, school, March year-end, summer, monsoon) and what to prepare",
    "list_products": "list all products the shop sells",
    "model_info": "how accurate the prediction model is",
    "none": "greetings, thanks, or questions about the earlier conversation that need no new data",
}


@dataclass
class ToolResult:
    name: str
    text: str


class ShopTools:
    def __init__(self, base_dir: Path):
        data_dir = base_dir / "data"
        model_path = base_dir / "outputs_judge" / "restock_judge_model.json"
        for path in (data_dir / "current_stock.csv", model_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} not found. Run generate_shop_dataset.py and train_restock_judge.py first."
                )
        self.features = pd.read_csv(data_dir / "current_stock.csv")
        self.products = self.features
        self.metrics_path = base_dir / "outputs_judge" / "metrics.json"
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)
        self.feature_names = list(self.model.get_booster().feature_names)
        self.categories = {c: sorted(self.products[c].unique()) for c in CATEGORICAL}
        self.dates = sorted(self.features["date"].unique())
        self.as_of = self.dates[-1]
        self._cache: tuple[str, pd.DataFrame] | None = None

    # ----- helpers -------------------------------------------------------
    def set_date(self, date: str) -> str:
        date = pd.Timestamp(date).strftime("%Y-%m-%d")
        if date not in self.dates:
            raise ValueError(f"Only the current stock snapshot ({self.dates[-1]}) is available.")
        self.as_of = date
        return date

    def _matrix(self, rows: pd.DataFrame) -> pd.DataFrame:
        x = rows[self.feature_names].copy()
        for c in CATEGORICAL:
            x[c] = pd.Categorical(x[c], categories=self.categories[c])
        return x

    def _today(self) -> pd.DataFrame:
        if self._cache and self._cache[0] == self.as_of:
            return self._cache[1]
        rows = self.features[self.features["date"] == self.as_of].copy()
        proba = self.model.predict_proba(self._matrix(rows))
        for i, c in enumerate(CLASSES):
            rows[f"p_{c}"] = proba[:, i]
        rows["prediction"] = np.array(CLASSES)[proba.argmax(axis=1)]
        self._cache = (self.as_of, rows)
        return rows

    def find_item(self, text: str) -> list[int]:
        """Return itemIDs mentioned in free text, best match first (ties all returned)."""
        if not text:
            return []
        lowered = text.lower()
        known = set(self.products["itemID"])
        ids = [int(n) for n in re.findall(r"\b\d{3}\b", lowered) if int(n) in known]
        if ids:
            return list(dict.fromkeys(ids))
        words = set(re.findall(r"[a-z0-9\-]+", lowered))
        scored = []
        for row in self.products.itertuples():
            name = row.product_name.lower()
            tokens = [t for t in re.findall(r"[a-z0-9\-]+", name) if len(t) > 2 or t.isdigit()]
            hits = sum(1 for t in tokens if t in words or t.rstrip("s") in words or t + "s" in words)
            score = 2.0 if name in lowered else hits / max(len(tokens), 1)
            if score >= 0.5:
                scored.append((score, hits, row.itemID))
        scored.sort(reverse=True)
        if not scored:
            return []
        best = scored[0][:2]
        return [item for s, h, item in scored if (s, h) == best]

    def _name(self, item: int) -> str:
        return self.products.loc[self.products["itemID"] == item, "product_name"].iloc[0]

    @staticmethod
    def _suggest_qty(row) -> int:
        rate = row.sold_28d / max(28 - row.stockout_days_28d, 7)
        if not math.isnan(row.sold_next_28d_last_year):
            rate = max(rate, row.sold_next_28d_last_year / 28)
        need = rate * (row.lead_time_days + 7 + 14) - row.stock_position
        return int(math.ceil(max(need, 1) / row.pack_size) * row.pack_size)

    def _reasons(self, rows: pd.DataFrame, cls: int, top: int = 4) -> list[str]:
        dm = xgb.DMatrix(self._matrix(rows), enable_categorical=True)
        contribs = self.model.get_booster().predict(dm, pred_contribs=True)[0, cls, :-1]
        row = rows.iloc[0]
        reasons = []
        for i in np.argsort(-contribs)[:top]:
            if contribs[i] <= 0:
                continue
            feat = self.feature_names[i]
            value = row[feat]
            if isinstance(value, (float, np.floating)):
                value = "n/a" if math.isnan(value) else round(float(value), 1)
            reasons.append(f"{READABLE.get(feat, feat)} = {value}")
        return reasons

    def _resolve_one(self, item: str, tool: str) -> int | ToolResult:
        matches = self.find_item(item)
        if not matches:
            return ToolResult(tool, f"No product matches '{item}'. Ask for the product list to see names.")
        if len(matches) > 1:
            names = ", ".join(f"{self._name(i)} (ID {i})" for i in matches)
            return ToolResult(tool, f"'{item}' matches several products: {names}. Ask which one.")
        return matches[0]

    # ----- tools ---------------------------------------------------------
    def reorder_now(self, top_n: int = 10) -> ToolResult:
        today = self._today()
        flagged = today[today["prediction"] == "REORDER_NOW"].sort_values("p_REORDER_NOW", ascending=False)
        if flagged.empty:
            return ToolResult("reorder_now", f"As of {self.as_of}: no items need reordering right now.")
        lines = [
            f"As of {self.as_of}: {len(flagged)} items should be reordered now "
            f"(showing {min(top_n, len(flagged))}, most urgent first):"
        ]
        for r in flagged.head(top_n).itertuples():
            lines.append(
                f"- {r.product_name} (ID {r.itemID}, {r.demand_pattern}): confidence {r.p_REORDER_NOW:.0%}, "
                f"stock+on-order {r.stock_position}, ~{r.est_days_of_cover:.0f} days left, "
                f"lead time {r.lead_time_days} days, rough order qty {self._suggest_qty(r)}"
            )
        return ToolResult("reorder_now", "\n".join(lines))

    def overstock(self, top_n: int = 10) -> ToolResult:
        today = self._today()
        flagged = today[today["prediction"] == "OVERSTOCK"].sort_values("stock_value", ascending=False)
        if flagged.empty:
            return ToolResult("overstock", f"As of {self.as_of}: nothing is overstocked.")
        lines = [
            f"As of {self.as_of}: {len(flagged)} items look overstocked, tying up about "
            f"INR {flagged['stock_value'].sum():,.0f} at cost "
            f"(showing {min(top_n, len(flagged))}, biggest value first):"
        ]
        for r in flagged.head(top_n).itertuples():
            lines.append(
                f"- {r.product_name} (ID {r.itemID}, {r.demand_pattern}): stock {r.stock_position} "
                f"worth INR {r.stock_value:,.0f}, sold {r.sold_28d:.0f} in last 28 days, "
                f"~{min(r.est_days_of_cover, 999):.0f} days of cover, confidence {r.p_OVERSTOCK:.0%}"
            )
        return ToolResult("overstock", "\n".join(lines))

    def item_status(self, item: str) -> ToolResult:
        item_id = self._resolve_one(item, "item_status")
        if isinstance(item_id, ToolResult):
            return item_id
        today = self._today()
        rows = today[today["itemID"] == item_id]
        if rows.empty:
            return ToolResult("item_status", f"{self._name(item_id)} was not on sale on {self.as_of}.")
        r = rows.iloc[0]
        peaks = self.products.loc[self.products["itemID"] == item_id, "peak_seasons"].iloc[0]
        lines = [
            f"{r['product_name']} (ID {item_id}) as of {self.as_of}: model says {r['prediction']} "
            f"(OK {r['p_OK']:.0%}, OVERSTOCK {r['p_OVERSTOCK']:.0%}, REORDER_NOW {r['p_REORDER_NOW']:.0%}).",
            f"Demand type: {r['demand_pattern']}; peak seasons: {peaks}.",
            f"Stock on hand {r['stock_on_hand']}, on order {r['on_order_qty']}, about "
            f"{min(r['est_days_of_cover'], 999):.0f} days of cover; lead time {r['lead_time_days']} days.",
            f"Sold {r['sold_7d']:.0f} in last 7 days and {r['sold_28d']:.0f} in last 28 days; "
            f"out of stock on {r['stockout_days_28d']:.0f} of the last 28 days.",
            "Main reasons for this decision: "
            + "; ".join(self._reasons(rows, CLASSES.index(r["prediction"])))
            + ".",
        ]
        if r["prediction"] == "REORDER_NOW":
            lines.append(f"Rough order quantity: {self._suggest_qty(next(rows.itertuples()))} units.")
        return ToolResult("item_status", "\n".join(lines))

    def shop_summary(self) -> ToolResult:
        today = self._today()
        counts = today["prediction"].value_counts()
        ran_out = today[(today["demand_pattern"] == "daily_staple") & (today["stockout_days_28d"] > 0)]
        over_value = today.loc[today["prediction"] == "OVERSTOCK", "stock_value"].sum()
        lines = [
            f"Shop summary as of {self.as_of} ({len(today)} products):",
            f"- REORDER_NOW: {counts.get('REORDER_NOW', 0)}, OVERSTOCK: {counts.get('OVERSTOCK', 0)}, "
            f"OK: {counts.get('OK', 0)}",
            f"- Stock held incl. on order, at cost: INR {today['stock_value'].sum():,.0f}; "
            f"of which in overstocked items: INR {over_value:,.0f}",
        ]
        if not ran_out.empty:
            lines.append(
                "- Daily items that ran out recently (possibly forgotten): "
                + ", ".join(f"{r.product_name} ({r.stockout_days_28d:.0f} days)" for r in ran_out.itertuples())
            )
        return ToolResult("shop_summary", "\n".join(lines))

    def seasonal_outlook(self, days: int = 60) -> ToolResult:
        as_of = pd.Timestamp(self.as_of)
        upcoming = {}
        for season, (month, day) in SEASON_PEAKS.items():
            peak = pd.Timestamp(as_of.year, month, day)
            upcoming[season] = peak if peak >= as_of else pd.Timestamp(as_of.year + 1, month, day)
        upcoming["festive"] = next(
            pd.Timestamp(d) - pd.Timedelta(days=7) for d in DIWALI if pd.Timestamp(d) - pd.Timedelta(days=7) >= as_of
        )
        soon = {s: p for s, p in upcoming.items() if (p - as_of).days <= days}
        if not soon:
            season, peak = min(upcoming.items(), key=lambda kv: kv[1])
            return ToolResult(
                "seasonal_outlook",
                f"No season peaks in the next {days} days. Next is {SEASON_NAMES[season]} around {peak.date()}.",
            )
        today = self._today()
        lines = [f"Season peaks within {days} days of {self.as_of}:"]
        for season, peak in sorted(soon.items(), key=lambda kv: kv[1]):
            lines.append(f"{SEASON_NAMES[season]} peaks around {peak.date()} ({(peak - as_of).days} days away):")
            items = today[today["peak_seasons"].str.split(";").apply(lambda s, season=season: season in s)]
            for r in items.itertuples():
                last_year = "n/a" if math.isnan(r.sold_next_28d_last_year) else f"{r.sold_next_28d_last_year:.0f}"
                lines.append(
                    f"- {r.product_name}: model {r.prediction}, stock+on-order {r.stock_position}, "
                    f"sold in the next 28 days last year {last_year}, lead time {r.lead_time_days} days"
                )
        return ToolResult("seasonal_outlook", "\n".join(lines))

    def list_products(self) -> ToolResult:
        lines = ["Products (ID - name - demand type - peak seasons):"]
        lines += [
            f"- {r.itemID} - {r.product_name} - {r.demand_pattern} - {r.peak_seasons}"
            for r in self.products.itertuples()
        ]
        return ToolResult("list_products", "\n".join(lines))

    def model_info(self) -> ToolResult:
        if not self.metrics_path.is_file():
            return ToolResult("model_info", "No metrics file found. Run train_restock_judge.py.")
        m = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        lines = [
            f"Restock judge: XGBoost trained on {m['train_rows']:,} rows before {m['test_start']} and "
            f"tested on {m['test_rows']:,} later rows of synthetic data.",
            f"Macro-F1 {m['macro_f1_xgboost']:.3f} vs {m['macro_f1_rule_of_thumb']:.3f} for the "
            "stock / recent-sales rule of thumb.",
        ]
        lines += [
            f"- {c}: precision {m['per_class'][c]['precision']:.2f}, recall {m['per_class'][c]['recall']:.2f}"
            for c in CLASSES
        ]
        return ToolResult("model_info", "\n".join(lines))

    def run(self, name: str, item: str = "", top_n: int = 10) -> ToolResult | None:
        top_n = max(1, min(int(top_n or 10), 25))
        handlers = {
            "reorder_now": lambda: self.reorder_now(top_n),
            "overstock": lambda: self.overstock(top_n),
            "item_status": lambda: self.item_status(item),
            "shop_summary": self.shop_summary,
            "seasonal_outlook": self.seasonal_outlook,
            "list_products": self.list_products,
            "model_info": self.model_info,
        }
        handler = handlers.get(name)
        return handler() if handler else None
