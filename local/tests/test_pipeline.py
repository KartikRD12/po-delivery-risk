"""Fast checks of the logic that matters most:  python -m pytest tests -q   (from local/)

They use a tiny hand-made world, so they do not need the generated data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "pipeline"))
import clear_to_build as ctb     # noqa: E402
import features                  # noqa: E402
import train_po_model as tpm     # noqa: E402

D = pd.Timestamp


def tiny_po(n=300, seed=0):
    rng = np.random.default_rng(seed)
    created = D("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    promise = created + pd.to_timedelta(rng.integers(30, 90, n), unit="D")
    po = pd.DataFrame({
        "po_line_id": [f"L{i}" for i in range(n)], "build_id": "B", "part_id": rng.choice(["P1", "P2", "P3"], n),
        "supplier_id": rng.choice(["S1", "S2"], n), "qty": 1.0, "need_date": promise, "created_date": created,
        "original_promise": promise, "ack_date": created + pd.Timedelta(days=5),
        "received_date": promise + pd.to_timedelta(rng.integers(-5, 40, n), unit="D"),
        "quoted_lead_days": 60, "unit_cost": 10.0, "log_unit_cost": 2.4, "complexity": 0.5,
        "is_new_part": 0, "single_source": 0, "region": "US", "commodity": "X"})
    po["hist_slip"] = (po.received_date - po.original_promise).dt.days
    ch = po.sample(100, random_state=1)[["po_line_id", "created_date", "original_promise"]]
    ch = ch.assign(change_date=ch.created_date + pd.Timedelta(days=20), push_days=10,
                   new_confirmed_date=ch.original_promise + pd.Timedelta(days=10))
    return po, ch.drop(columns=["created_date", "original_promise"])


def test_features_do_not_see_the_future():
    """Changing everything that happens after the snapshot day must not change any feature."""
    po, ch = tiny_po()
    asof = pd.date_range("2024-06-03", "2024-08-05", freq="W-MON")
    before = features.build_snapshots(po, ch, asof)
    po2, last = po.copy(), asof[-1]
    future = po2.received_date > last
    po2.loc[future, "received_date"] += pd.Timedelta(days=100)
    po2["hist_slip"] = (po2.received_date - po2.original_promise).dt.days
    after = features.build_snapshots(po2[po2.created_date <= last], ch[ch.change_date <= last], asof)
    pd.testing.assert_frame_equal(before[features.FEATURES], after[features.FEATURES], check_categorical=False)


def test_labels_are_as_known_on_the_cutoff():
    po, ch = tiny_po()
    snaps = features.build_snapshots(po, ch, pd.date_range("2024-06-03", "2024-09-30", freq="W-MON"))
    cutoff = D("2024-09-30")
    rows = tpm.mature(snaps, cutoff)
    assert len(rows) and (rows.snapshot_date <= cutoff).all()
    assert (rows.confirmed_date_asof + pd.to_timedelta(rows.slip_vs_confirmed, unit="D") <= cutoff).all()
    late = snaps.assign(received_date=snaps.received_date.where(snaps.received_date <= cutoff))
    pd.testing.assert_series_equal(rows.slip_vs_confirmed, tpm.mature(late, cutoff).slip_vs_confirmed)


def brute_force(demand, supply, on_hand, arrival):
    out = {}
    for part, d in demand.sort_values(["kit_date", "build_id"]).groupby("part_id"):
        sup = sorted((a, q) for a, q, p in zip(arrival, supply.qty, supply.part_id) if p == part)
        need = -on_hand.get(part, 0)
        for r in d.itertuples():
            need += r.qty
            got, day = 0.0, 0 if need <= 1e-6 else ctb.NEVER
            for a, q in sup:
                if need <= 1e-6:
                    break
                got += q
                if got >= need - 1e-6:
                    day = a
                    break
            out[r.build_id, part] = day
    return out


def test_allocation_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(30):
        demand = pd.DataFrame([(b, p, float(rng.integers(1, 4)), D("2025-01-01") + pd.Timedelta(days=7 * i))
                               for i, b in enumerate("ABCD") for p in ("P1", "P2", "P3")],
                              columns=["build_id", "part_id", "qty", "kit_date"])
        supply = pd.DataFrame({"part_id": rng.choice(["P1", "P2"], 9), "qty": rng.integers(1, 4, 9).astype(float)})
        on_hand = pd.Series({"P1": 2.0, "P2": 0.0, "P3": 5.0})
        arrivals = rng.integers(1, 60, (5, 9)).astype(float)
        d, ready = ctb.allocate(demand, supply, on_hand, arrivals)
        for s in range(5):
            expected = brute_force(demand, supply, on_hand, arrivals[s])
            assert [expected[k] for k in zip(d.build_id, d.part_id)] == list(ready[s])


def test_revenue_is_attributed_to_the_part_that_blocks():
    today = D("2025-07-01")
    horizon = pd.DataFrame({"build_id": ["A"], "kit_date": [D("2025-08-25")], "build_date": [D("2025-09-01")],
                            "tool_value_musd": [10.0]})       # ships 22 Sep: 8 days of slack
    demand = pd.DataFrame({"build_id": "A", "part_id": ["P1", "P2"], "qty": 1.0})
    parts = pd.DataFrame({"part_id": ["P1", "P2"], "commodity": "X", "supplier_id": "S"})
    kit = 55
    ready = np.array([[kit + 20, 1], [kit + 20, kit + 15], [kit + 2, 1], [1, 1]], dtype=float)
    h, delay, b = ctb.summarise_builds(horizon, demand, ready, parts, today)
    assert list(delay[:, 0]) == [20, 20, 2, 0]
    assert h.p_clear_to_build[0] == 0.25 and h.p_miss_quarter[0] == 0.5 and h.revenue_at_risk_musd[0] == 5.0
    p1 = b.set_index("part_id").loc["P1"]
    assert p1.p_blocks_build == 0.75 and p1.revenue_driven_musd == 5.0
    assert p1.revenue_saved_if_expedited_musd == 2.5          # in run 2 the other part is late as well


def test_overdue_build_with_all_parts_is_clear():
    h, _, _ = ctb.summarise_builds(
        pd.DataFrame({"build_id": ["A"], "kit_date": [D("2025-06-20")], "build_date": [D("2025-06-27")],
                      "tool_value_musd": [1.0]}),
        pd.DataFrame({"build_id": ["A"], "part_id": ["P1"], "qty": [1.0]}), np.zeros((4, 1)),
        pd.DataFrame({"part_id": ["P1"], "commodity": ["X"], "supplier_id": ["S"]}), D("2025-07-01"))
    assert h.p_clear_to_build[0] == 1.0
