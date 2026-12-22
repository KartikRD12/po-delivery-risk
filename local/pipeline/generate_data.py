"""Step 1 - Generate a synthetic semiconductor-equipment supply chain.

The world has suppliers, purchased parts, tool products with bills of materials (BOMs),
a weekly build schedule, and one PO line per (build, part). Each PO line gets a hidden
"true" slip driven by realistic causes (supplier reliability, backlog, holidays, supplier
disruptions, part complexity...). Suppliers reveal part of that slip over time by pushing
their confirmed date out, which is exactly what makes the problem tricky in real ERPs.

Two views are written:
  data/erp_*.csv     - what the ERP knows on TODAY (no future receipts, changes or POs)
  data/truth_*.csv   - the full ground truth, used ONLY for backtesting at the end
"""
import numpy as np
import pandas as pd

from config import (DATA_DIR, SEED, START, END, TODAY, KITTING_LEAD_DAYS, PLANNING_BUFFER_DAYS)

REGIONS = {  # region: (typical slip in days, weight in supplier base)
    "Taiwan": (4, 0.18), "Japan": (2, 0.18), "Korea": (3, 0.10), "China": (6, 0.10),
    "Singapore": (3, 0.08), "US": (3, 0.26), "Germany": (2, 0.10),
}
COMMODITIES = {  # commodity: (quoted lead time days, extra slip days, typical unit cost $)
    "RF Power": (70, 4, 40_000), "Vacuum": (56, 2, 25_000), "Robotics": (84, 5, 60_000),
    "Ceramics": (98, 6, 15_000), "Quartz": (63, 3, 8_000),
    "Precision Machining": (42, 1, 5_000), "Electrical": (28, 0, 1_500),
    "Gas Delivery": (49, 2, 12_000),
}
PRODUCTS = {  # product family: (share of builds, tool value range $M)
    "ETCH-X": (0.35, (4.0, 7.0)), "DEP-Y": (0.30, (3.5, 6.0)),
    "IMP-Z": (0.15, (5.0, 8.0)), "MET-W": (0.20, (2.5, 4.5)),
}
LUNAR_NEW_YEAR = pd.to_datetime(["2023-01-22", "2024-02-10", "2025-01-29", "2026-02-17"])
LNY_REGIONS = {"Taiwan", "China", "Korea", "Singapore"}


def make_suppliers(rng, n=60):
    regions = list(REGIONS)
    region = rng.choice(regions, n, p=[REGIONS[r][1] for r in regions])
    commodity = np.array([list(COMMODITIES)[i % len(COMMODITIES)] for i in range(n)])
    rng.shuffle(commodity)
    trend = rng.normal(0, 1.5, n)
    deteriorating = rng.random(n) < 0.12            # a few suppliers get steadily worse
    trend[deteriorating] += rng.uniform(4, 8, deteriorating.sum())
    return pd.DataFrame({
        "supplier_id": [f"S{i:03d}" for i in range(n)],
        "region": region,
        "commodity": commodity,
        "base_slip": [REGIONS[r][0] for r in region] + rng.normal(0, 3, n),
        "trend_per_year": trend,
        "noise_scale": rng.uniform(2, 6, n),
        "ack_prob": rng.uniform(0.5, 0.98, n),
        "ack_delay_mean": rng.uniform(2, 15, n),
        "transparency": rng.uniform(0.3, 0.9, n),   # how much of a slip they reveal early
    })


def make_parts(rng, suppliers, n_common=40, n_per_product=35):
    n = n_common + n_per_product * len(PRODUCTS)
    commodity = rng.choice(list(COMMODITIES), n)
    sup_by_com = suppliers.groupby("commodity")["supplier_id"].apply(list).to_dict()
    supplier = [rng.choice(sup_by_com[c]) for c in commodity]
    quoted = np.array([COMMODITIES[c][0] for c in commodity]) * rng.uniform(0.8, 1.3, n)
    cost = np.array([COMMODITIES[c][2] for c in commodity]) * rng.lognormal(0, 0.5, n)
    return pd.DataFrame({
        "part_id": [f"P{i:04d}" for i in range(n)],
        "commodity": commodity,
        "supplier_id": supplier,
        "quoted_lead_days": (np.round(quoted / 7) * 7).astype(int),
        "unit_cost": cost.round(0),
        "complexity": rng.random(n).round(2),
        "is_new_part": rng.random(n) < 0.10,
        "single_source": rng.random(n) < 0.40,
        "safety_stock_units": np.where(rng.random(n) < 0.45, rng.integers(1, 4, n), 0),
    })


def make_bom(rng, parts, n_common=40, n_per_product=35):
    rows = []
    common = parts.part_id[:n_common].to_numpy()
    for k, prod in enumerate(PRODUCTS):
        own = parts.part_id[n_common + k * n_per_product: n_common + (k + 1) * n_per_product]
        shared = rng.choice(common, 12, replace=False)
        for p in list(own) + list(shared):
            rows.append((prod, p, int(rng.integers(1, 5))))
    return pd.DataFrame(rows, columns=["product", "part_id", "qty_per_tool"])


def make_builds(rng):
    weeks = pd.date_range(START, END, freq="W-MON")
    rows, b = [], 0
    for i, wk in enumerate(weeks):
        t = i / 52
        rate = 5.5 + 2.0 * np.sin(2 * np.pi * t / 2.0) + 0.6 * t   # industry cycle + growth
        for _ in range(rng.poisson(max(rate, 1))):
            prod = rng.choice(list(PRODUCTS), p=[v[0] for v in PRODUCTS.values()])
            lo, hi = PRODUCTS[prod][1]
            build_date = wk + pd.Timedelta(days=int(rng.integers(0, 5)))
            rows.append((f"B{b:05d}", prod, build_date, round(rng.uniform(lo, hi), 2)))
            b += 1
    df = pd.DataFrame(rows, columns=["build_id", "product", "build_date", "tool_value_musd"])
    df["kit_date"] = df.build_date - pd.Timedelta(days=KITTING_LEAD_DAYS)
    return df


def make_po_lines(rng, builds, bom, parts, suppliers):
    po = builds[["build_id", "product", "kit_date"]].merge(bom, on="product")
    po = po.merge(parts, on="part_id").merge(
        suppliers.drop(columns="commodity"), on="supplier_id")
    n = len(po)
    po["need_date"] = po.kit_date - pd.Timedelta(days=PLANNING_BUFFER_DAYS)  # planning buffer
    po["created_date"] = po.need_date - pd.to_timedelta(
        po.quoted_lead_days + rng.integers(0, 8, n), unit="D")
    po["original_promise"] = po.need_date          # supplier accepts the requested date
    po["qty"] = po.qty_per_tool

    # ---- hidden slip drivers (the model never sees these directly) ----
    years = (po.need_date - START).dt.days / 365
    month = po.need_date.dt.to_period("M")
    monthly = po.groupby(["supplier_id", month]).size()
    load = monthly / monthly.groupby(level=0).transform("mean")
    load_ratio = pd.Series(load.loc[list(zip(po.supplier_id, month))].to_numpy(), index=po.index)

    near_lny = np.zeros(n, bool)
    for d in LUNAR_NEW_YEAR:
        near_lny |= ((po.need_date >= d - pd.Timedelta(days=10)) &
                     (po.need_date <= d + pd.Timedelta(days=25))).to_numpy()
    lny = near_lny & po.region.isin(LNY_REGIONS).to_numpy()
    md = po.need_date.dt.month * 100 + po.need_date.dt.day
    golden = ((po.region == "Japan") & (md >= 422) & (md <= 515)).to_numpy()
    qtr_end = (po.need_date.dt.month.isin([3, 6, 9, 12]) & (po.need_date.dt.day >= 15)).to_numpy()

    # supplier disruptions: windows where everything from that supplier is very late
    shock = np.zeros(n)
    for sid, idx in po.groupby("supplier_id").groups.items():
        for _ in range(rng.poisson(0.6 * 3)):
            s0 = START + pd.Timedelta(days=int(rng.integers(0, (END - START).days)))
            s1 = s0 + pd.Timedelta(days=int(rng.integers(21, 57)))
            hit = (po.loc[idx, "need_date"] >= s0) & (po.loc[idx, "need_date"] <= s1)
            shock[np.asarray(idx)[hit.to_numpy()]] += rng.uniform(12, 35)

    acked = rng.random(n) < po.ack_prob.to_numpy()
    slip = (po.base_slip - 6 + po.trend_per_year * years
            + np.clip(8 * (load_ratio - 1), -4, 12)
            + po.commodity.map({c: v[1] for c, v in COMMODITIES.items()})
            + 3 * po.complexity + 6 * po.is_new_part
            + 8 * lny + 4 * golden - 2 * qtr_end + shock + 4 * (~acked)
            + rng.standard_t(3, n) * po.noise_scale * 0.6).to_numpy()
    slip = np.clip(np.round(slip), -10, 90).astype(int)

    po["received_date"] = po.original_promise + pd.to_timedelta(slip, unit="D")
    po["received_date"] = po[["received_date"]].assign(
        floor=po.created_date + pd.Timedelta(days=7)).max(axis=1)
    po["true_slip_days"] = (po.received_date - po.original_promise).dt.days

    ack_delay = np.ceil(rng.exponential(po.ack_delay_mean.to_numpy())).astype(int)
    ack_date = po.created_date + pd.to_timedelta(ack_delay, unit="D")
    acked &= (ack_date < po.received_date).to_numpy()
    po["ack_date"] = ack_date.where(acked)

    po.insert(0, "po_line_id", [f"L{i:06d}" for i in range(n)])
    changes = make_date_changes(rng, po)
    keep = ["po_line_id", "build_id", "part_id", "supplier_id", "qty", "need_date",
            "created_date", "original_promise", "ack_date", "received_date", "true_slip_days"]
    return po[keep], changes


def make_date_changes(rng, po):
    """Suppliers push the confirmed date out in 1-3 steps, revealing part of the slip."""
    rows = []
    late = po[po.true_slip_days > 3]
    for r in late.itertuples():
        k = 1 + (r.true_slip_days > 15) + (r.true_slip_days > 30) + (rng.random() < 0.3)
        reveal = np.clip(r.transparency + rng.normal(0, 0.15), 0, 1)
        total = int(round(r.true_slip_days * reveal))
        if total <= 0:
            continue
        parts = np.diff(np.concatenate([[0], np.sort(rng.integers(0, total + 1, k - 1)), [total]]))
        span = (r.received_date - r.created_date).days
        days = np.sort(rng.integers(int(span * 0.25), max(int(span * 0.25) + 1, span - 1), k))
        cum = 0
        for d, p in zip(days, parts):
            if p <= 0:
                continue
            cum += int(p)
            rows.append((r.po_line_id, r.created_date + pd.Timedelta(days=int(d)), int(p),
                         r.original_promise + pd.Timedelta(days=cum)))
    return pd.DataFrame(rows, columns=["po_line_id", "change_date", "push_days",
                                       "new_confirmed_date"])


def erp_view(po, changes):
    """Cut the truth down to what an ERP would contain on TODAY."""
    erp = po[po.created_date <= TODAY].drop(columns="true_slip_days").copy()
    erp.loc[erp.received_date > TODAY, "received_date"] = pd.NaT
    erp.loc[erp.ack_date > TODAY, "ack_date"] = pd.NaT
    ch = changes[(changes.change_date <= TODAY) & changes.po_line_id.isin(erp.po_line_id)]
    return erp, ch


def main():
    rng = np.random.default_rng(SEED)
    DATA_DIR.mkdir(exist_ok=True)
    suppliers = make_suppliers(rng)
    parts = make_parts(rng, suppliers)
    bom = make_bom(rng, parts)
    builds = make_builds(rng)
    po, changes = make_po_lines(rng, builds, bom, parts, suppliers)
    erp_po, erp_changes = erp_view(po, changes)

    # Master data is "public"; hidden supplier behaviour parameters are not exported to ERP.
    suppliers[["supplier_id", "region", "commodity"]].to_csv(DATA_DIR / "erp_suppliers.csv", index=False)
    parts.to_csv(DATA_DIR / "erp_parts.csv", index=False)
    bom.to_csv(DATA_DIR / "erp_bom.csv", index=False)
    builds.to_csv(DATA_DIR / "erp_builds.csv", index=False)
    erp_po.to_csv(DATA_DIR / "erp_po_lines.csv", index=False)
    erp_changes.to_csv(DATA_DIR / "erp_po_changes.csv", index=False)
    po.to_csv(DATA_DIR / "truth_po_lines.csv", index=False)
    changes.to_csv(DATA_DIR / "truth_po_changes.csv", index=False)
    suppliers.to_csv(DATA_DIR / "truth_suppliers.csv", index=False)

    print(f"[1] suppliers={len(suppliers)} parts={len(parts)} builds={len(builds)} "
          f"po_lines={len(po)} (in ERP today: {len(erp_po)}, open: {erp_po.received_date.isna().sum()}) "
          f"date_changes={len(changes)}")
    print(f"    true slip vs original promise: mean={po.true_slip_days.mean():.1f}d, "
          f"late>7d={(po.true_slip_days > 7).mean():.0%}")


if __name__ == "__main__":
    main()
