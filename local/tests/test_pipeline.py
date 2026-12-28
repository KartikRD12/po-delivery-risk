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
        "is_new_part": 0, "single_source": 0, "region": "US", "commodity": "X", "po_type": "NB"})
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
    demand = pd.DataFrame({"build_id": "A", "part_id": ["P1", "P2"], "qty": 1.0, "kit_date": D("2025-08-25")})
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
        pd.DataFrame({"build_id": ["A"], "part_id": ["P1"], "qty": [1.0], "kit_date": [D("2025-06-20")]}), np.zeros((4, 1)),
        pd.DataFrame({"part_id": ["P1"], "commodity": ["X"], "supplier_id": ["S"]}), D("2025-07-01"))
    assert h.p_clear_to_build[0] == 1.0


def test_part_needed_later_in_the_build_does_not_block_the_start():
    today = D("2025-07-01")
    horizon = pd.DataFrame({"build_id": ["A"], "kit_date": [D("2025-07-11")], "build_date": [D("2025-07-18")], "tool_value_musd": [1.0]})
    demand = pd.DataFrame({"build_id": "A", "part_id": ["P1", "P2"], "qty": 1.0, "kit_date": [D("2025-07-11"), D("2025-07-31")]})
    parts = pd.DataFrame({"part_id": ["P1", "P2"], "commodity": "X", "supplier_id": "S"})
    ready = np.array([[5, 25], [5, 33], [14, 25]], dtype=float)          # days from today that P1 and P2 arrive
    h, delay, _ = ctb.summarise_builds(horizon, demand, ready, parts, today)
    assert list(delay[:, 0]) == [0, 3, 4]


def test_placeholder_dates_do_not_distort_the_averages():
    """A few parts "due" on 31 Dec 2030 that arrived long ago must not make their supplier look years early."""
    po, ch = tiny_po()
    normal = features.build_snapshots(po, ch, [D("2024-12-02")])
    po.loc[po.index[:3], "original_promise"] = D("2030-12-31")
    po["hist_slip"] = (po.received_date - po.original_promise).dt.days
    odd = features.build_snapshots(po, ch, [D("2024-12-02")])
    assert odd.network_slip_90d.min() > normal.network_slip_90d.min() - 10
    assert (odd.sup_mean_slip_365d - normal.sup_mean_slip_365d).abs().max() < 10


def test_shipping_notices_count_only_from_the_day_they_are_known():
    """SAP data has shipping notices: one for part of the line on 5 May, the rest on 2 June."""
    po = pd.DataFrame({"po_line_id": ["L"], "part_id": "P", "supplier_id": "S", "created_date": D("2025-04-01"),
                       "original_promise": D("2025-06-10"), "ack_date": pd.NaT, "received_date": D("2025-06-20"),
                       "first_ship_date": D("2025-05-05"), "full_ship_date": D("2025-06-02"), "quoted_lead_days": 60.0,
                       "hist_slip": 10.0, "is_new_part": 0, "single_source": 0, "region": "US", "commodity": "X", "po_type": "NB",
                       "complexity": 0.5, "log_unit_cost": 1.0, "qty": 1.0, "need_date": D("2025-06-10")})
    changes = pd.DataFrame({"po_line_id": pd.Series(dtype=str), "change_date": pd.Series(dtype="datetime64[ns]"),
                            "push_days": pd.Series(dtype=int), "new_confirmed_date": pd.Series(dtype="datetime64[ns]")})
    s = features.build_snapshots(po, changes, pd.to_datetime(["2025-05-04", "2025-05-05", "2025-06-01", "2025-06-02"]))
    assert list(s.shipped_stage) == [0, 1, 1, 2]


def test_trusting_the_date_never_means_arrival_in_the_past(monkeypatch):
    """An overdue line cannot arrive before today, so the simple baseline must not be charged for that."""
    n = 40
    test = pd.DataFrame({c: 0.0 for c in features.FEATURES}, index=range(n)).assign(
        supplier_id="S", days_to_confirmed_due=np.where(np.arange(n) < 20, -30, 10), is_late=np.arange(n) % 2,
        slip_vs_confirmed=np.where(np.arange(n) < 20, 40, 5))
    for c in features.CATEGORICAL_FEATURES:
        test[c] = pd.Categorical(["X"] * n)
    monkeypatch.setitem(tpm.PARAMS, "n_estimators", 5)
    metrics = tpm.evaluate(test, test, tpm.fit_models(test), 0.0)[0]
    assert metrics["MAE days"][0] == (10 * 20 + 5 * 20) / n              # 40 late but known 30 of them; 5 late


def test_trouble_signals_come_from_the_open_lines():
    """S1 has 4 open lines on 1 June: one 10 days overdue, one pushed out in May, one pushed out in January, one fine."""
    asof, due = D("2025-06-01"), pd.to_datetime(["2025-05-22", "2025-07-01", "2025-07-01", "2025-07-01", "2025-07-01"])
    po = pd.DataFrame({"po_line_id": list("ABCDE"), "part_id": ["P1", "P1", "P2", "P2", "P1"], "supplier_id": ["S1"] * 4 + ["S2"],
                       "created_date": D("2025-01-01"), "original_promise": due, "ack_date": pd.NaT, "received_date": pd.NaT,
                       "quoted_lead_days": 60.0, "hist_slip": np.nan, "is_new_part": 0, "single_source": 0, "region": "US",
                       "commodity": "X", "po_type": "NB", "complexity": 0.5, "log_unit_cost": 1.0, "qty": 1.0, "need_date": due})
    po["received_date"] = pd.to_datetime(po.received_date)
    changes = pd.DataFrame({"po_line_id": ["B", "C", "E"], "change_date": pd.to_datetime(["2025-05-20", "2025-01-20", "2025-05-20"]),
                            "push_days": [14, 14, -14], "new_confirmed_date": D("2025-07-15")})
    s = features.build_snapshots(po, changes, [asof]).set_index("po_line_id")
    assert list(s.sup_overdue_share) == [0.25] * 4 + [0]
    assert list(s.sup_pushed_share_30d) == [0.25] * 4 + [0]                   # E moved to an earlier date: no push-out
    assert list(s.part_most_overdue_days) == [10, 10, 0, 0, 10]


def test_watch_list_holds_only_what_a_buyer_can_still_save():
    lines = pd.DataFrame({"supplier_id": ["S1", "S1", "S1", "S2", "PLANT-2000", "S3", "S4", "S5"],
                          "part_id": ["P1", "P1", "P2", "P1", "P1", "P1", "P1", "P1"], "shipped_stage": [0, 1, 0, 2, 0, 0, 0, 0],
                          "days_to_confirmed_due": [20, 15, 90, 30, 30, 14, 91, 40]}, index=range(10, 18))
    score = pd.Series([.1, .9, .5, .9, .9, .9, .9, .6], index=lines.index)
    # 10: same supplier and part as 11 | 13: shipped | 14: own plant | 15: too soon | 16: too far away
    assert list(tpm.watch_list(lines, score).index) == [11, 17, 12]


def test_days_of_warning_end_when_the_date_moves_or_passes():
    rows = pd.DataFrame({"po_line_id": list("abc"), "snapshot_date": D("2025-01-06"), "confirmed_date_asof": D("2025-02-05")}, index=[7, 3, 9])
    changes = pd.DataFrame({"po_line_id": list("aabb"), "push_days": [5, 5, -5, 9],
                            "change_date": pd.to_datetime(["2025-01-01", "2025-01-16", "2025-01-10", "2025-03-01"])})
    assert tpm.days_of_warning(rows, changes).to_dict() == {7: 10, 3: 30, 9: 30}


def test_simple_rule_uses_the_past_of_the_same_supplier():
    train = pd.DataFrame({"supplier_id": ["S1"] * 200 + ["S2"] * 200, "shipped_stage": 0, "days_to_confirmed_due": 20})
    late = pd.Series([1] * 180 + [0] * 20 + [0] * 200)
    test = pd.DataFrame({"supplier_id": ["S2", "NEW", "S1"], "shipped_stage": 0, "days_to_confirmed_due": 25}, index=[5, 1, 3])
    rate = tpm.simple_rule(train, test, late)
    assert list(rate.index) == [5, 1, 3] and rate[5] < 0.02 and rate[1] == late.mean() and 0.88 < rate[3] < 0.9


def test_reasons_are_written_for_buyers():
    """Every model input has a plain text, or none if the value says nothing to a buyer."""
    for name in features.FEATURES:
        texts = features.READABLE[name]
        values = ["X"] if name in features.CATEGORICAL_FEATURES else range(len(texts)) if isinstance(texts, list) else [12.0, 0.37, 0.0, np.nan]
        got = [features.reason_text(name, v) for v in values]
        assert any(got) and not any(bad in text for text in got for bad in ("nan", "unknown days", "{", "|", "_", " = ")), (name, got)
        assert not any(text.startswith("-") or text.endswith("-") for text in got), (name, got)
    assert features.reason_text("sup_late_rate_365d", 0.87) == "supplier was late in 87% of its deliveries (12 months)"
    assert features.reason_text("part_mean_slip_hist", -4.0) == "this part came 4 days early on average so far"
    assert features.reason_text("n_date_changes", 0.0) == "still the original date"
    assert features.reason_text("shipped_stage", 0.0) == "nothing shipped yet"
    assert features.reason_text("due_month", 12) == "due in December"
    for name, value in (("due_quarter_end", 0), ("is_acked", 1), ("days_open_unacked", 0.0), ("sup_overdue_share", np.nan)):
        assert features.reason_text(name, value) == "", name
    assert features.reason_text("log_unit_cost", float(np.log1p(1250))) == "unit price is about $1,250"


def test_reasons_do_not_repeat_and_skip_the_due_date():
    class Model:                                          # the inputs in FEATURES order, all pushing the risk up
        def predict(self, X, pred_contrib):
            return np.tile(np.arange(X.shape[1] + 1, 0, -1.0), (len(X), 1))
    df = pd.DataFrame({c: "X" if c in features.CATEGORICAL_FEATURES else 0.0 for c in features.FEATURES}, index=[7, 8]).assign(
        days_to_ack=np.nan)                               # is_acked = 0 and days_to_ack = missing mean the same
    first = [f for f in features.FEATURES if f != "days_to_confirmed_due"]
    got = tpm.top_reasons(Model(), df, k=len(first))[0].split("; ")
    assert "" not in got and len(got) == len(set(got)) and got.count("no supplier confirmation recorded") == 1
    assert not any(t.startswith("due in 0 days") for t in got) and got[0] == features.reason_text(first[0], 0.0)
    assert len(tpm.top_reasons(Model(), df)[0].split("; ")) == 3 and tpm.top_reasons(Model(), df[:0]) == []


def test_watch_list_test_also_counts_every_po_once(monkeypatch):
    weeks = [D("2025-01-06"), D("2025-01-13"), D("2025-01-20")]
    test = pd.DataFrame({"po_line_id": ["A", "B", "A", "C", "A", "C"], "supplier_id": ["S1", "S2", "S1", "S3", "S1", "S3"], "part_id": "P1",
                         "shipped_stage": 0, "days_to_confirmed_due": 30, "snapshot_date": [w for w in weeks for _ in range(2)],
                         "confirmed_date_asof": D("2025-02-20"), "received_date": D("2025-03-20"),
                         "is_late": [1, 0, 1, 0, 1, 0], "slip_vs_confirmed": [40, 0, 40, 0, 40, 0]}, index=range(50, 56))
    scores = pd.DataFrame({"p_late": [.9, .8, .7, .6, .3, .6], "p_very_late": 0.0}, index=test.index)
    monkeypatch.setattr(tpm, "predict", lambda models, df: scores.loc[df.index])
    changes = pd.DataFrame({"po_line_id": ["A"], "change_date": [D("2025-01-10")], "push_days": [5]})
    train = test.assign(is_late=[1, 0, 1, 0, 1, 0])
    half, full = tpm.evaluate_watch_list(train, test, None, changes, shares=(0.5, 1.0)).to_dict("records")
    assert half["rows checked"] == 3 and half["different PO lines"] == 2 and half["suppliers"] == 2          # A, A, C
    assert abs(half["late: model"] - 2 / 3) < 1e-9 and half["late, each PO once: model"] == 0.5
    assert full["rows checked"] == 6 and full["late: model"] == 0.5 and abs(full["late, each PO once: model"] - 1 / 3) < 1e-9
    assert abs(full["late, each PO once: all lines"] - 1 / 3) < 1e-9


def test_chances_are_compared_with_what_really_happened(monkeypatch):
    n = 17                                                # rows 0-9: 85% shown, 6 late; rows 10-14: 10% shown, 1 late
    test = pd.DataFrame({"supplier_id": [f"S{i}" for i in range(15)] + ["S0", "S16"], "part_id": "P1", "shipped_stage": 0,
                         "days_to_confirmed_due": [30] * 16 + [5], "snapshot_date": D("2025-01-06"),
                         "slip_vs_confirmed": [40] * 2 + [20] * 4 + [0] * 4 + [20] + [0] * 4 + [90, 90]}, index=range(100, 100 + n))
    chances = pd.DataFrame({"p_late": [.85] * 10 + [.10] * 5 + [.80, .99], "p_very_late": .05}, index=test.index)
    monkeypatch.setattr(tpm, "predict", lambda models, df: chances.loc[df.index])
    got = tpm.check_chances(None, test).set_index(["alarm", "chance"])           # row 15: same part, less risky; row 16: too close
    assert got.loc[("late", "80-90%"), "rows"] == 10 and abs(got.loc[("late", "80-90%"), "really"] - 0.6) < 1e-9
    assert got.loc[("late", "0-20%"), "rows"] == 5 and abs(got.loc[("late", "0-20%"), "really"] - 0.2) < 1e-9
    assert got.loc[("very late", "0-20%"), "rows"] == 15 and abs(got.loc[("very late", "0-20%"), "really"] - 2 / 15) < 1e-9
    assert len(got) == 3 and abs(got.loc[("late", "80-90%"), "shown"] - 0.85) < 1e-9
    assert tpm.check_chances(None, test.assign(shipped_stage=2)).empty           # nothing to call about: empty, no error


def test_train_vs_test_shows_a_model_that_only_memorised(monkeypatch):
    def rows(first, late, supplier):                      # 20 rows a week, every supplier + part once a week
        n = len(late)
        return pd.DataFrame({"po_line_id": [f"{first}-{i}" for i in range(n)], "supplier_id": supplier, "part_id": [f"P{i}" for i in range(n)],
                             "shipped_stage": 0, "days_to_confirmed_due": 30, "snapshot_date": D(first), "is_late": late,
                             "slip_vs_confirmed": [40 if x else 0 for x in late]}, index=range(1000 * len(first) + int(first[-2:]) * 100, 1000 * len(first) + int(first[-2:]) * 100 + n))
    train = rows("2025-01-06", [1] * 10 + [0] * 10, ["A"] * 10 + ["B"] * 10)
    test = rows("2025-06-02", [1, 0] * 10, ["A"] * 10 + ["B"] * 10)
    overdue = rows("2025-06-09", [1], ["A"]).assign(days_to_confirmed_due=-20)                 # nothing to call about: not counted
    test = pd.concat([test, overdue])
    chance = pd.Series([.9] * 10 + [.1] * 10, index=train.index)                               # knows every answer of the training weeks
    chance = pd.concat([chance, pd.Series([.9] * 10 + [.1] * 10 + [.99], index=test.index)])   # on new weeks it is a coin toss
    fake = pd.DataFrame({"p_late": chance, "p_very_late": 0.0, "slip_p10": -5.0, "slip_p50": (chance > .5) * 40.0, "slip_p90": 20.0})
    monkeypatch.setattr(tpm, "predict", lambda models, df, widen=0.0: fake.loc[df.index])
    t = tpm.train_vs_test(train, test, None).set_index("measure")
    assert list(t.columns) == ["train", "test", "test without ML", "meaning"] and list(t.index) == list(tpm.MEASURES)
    t = t.drop(columns="meaning")
    assert t.loc["rows"].tolist() == [20, 20, 20]
    assert t.loc["late rate"].tolist() == [50, 50, 50]
    names = ["top of the list", "precision", "recall", "accuracy", "AUC", "MAE", "coverage"]
    assert t.train[names].tolist() == [100, 100, 100, 100, 100, 0, 50]
    assert t.test[names].tolist() == [100, 50, 50, 50, 50, 20, 50]
    assert t["test without ML"][names[1:-1]].tolist() == [50, 50, 50, 50, 20] and np.isnan(t["test without ML"]["coverage"])
    nothing = tpm.train_vs_test(train, overdue, None)                                          # no line to call about: no error
    assert nothing.test.isna().all() and nothing.train.notna().all()
