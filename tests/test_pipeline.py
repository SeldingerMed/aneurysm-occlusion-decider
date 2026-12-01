import json
import math

import numpy as np
import pytest

from outcomes.assemble import covariates, select_partitions, size_mm
from outcomes.fit import auc, build_data, imputation_means
from outcomes.model import Design, Model
from outcomes.predict import Predictor


def _row(**kw):
    base = dict(pmid="1", modality="FD", timepoint="followup", months=12, n=100, subgroup_variable=None,
                subgroup_value=None, device=None, weight=1.0, months_model=12.0, family="fd",
                complete_events=70, adequate_events=None)
    base.update(kw)
    base.setdefault("cov", covariates(base))
    return base


def test_size_bins():
    assert size_mm({"mean_size_mm": 8.2}) == 8.2
    assert size_mm({"size_min_mm": 7, "size_max_mm": 10}) == 8.5
    assert size_mm({"size_max_mm": 7}) == pytest.approx(4.55)
    assert size_mm({"size_min_mm": 25}) == pytest.approx(32.5)
    assert size_mm({"size_min_mm": 100, "size_max_mm": 1000}) is None  # volume bins, not mm


def test_location_covariates():
    c = covariates({"location": "basilar tip"})
    assert c["posterior"] == 1.0 and c["bifurcation"] == 1.0
    c = covariates({"location": "paraclinoid ICA"})
    assert c["posterior"] == 0.0 and c["bifurcation"] == 0.0
    c = covariates({"location": "mixed"})
    assert c["posterior"] is None and c["bifurcation"] is None
    assert covariates({"ruptured": "ruptured"})["ruptured"] == 1.0
    assert covariates({"ruptured": "mixed", "pct_ruptured": 40})["ruptured"] == 0.4


def test_subgroups_replace_overall_when_they_partition():
    rows = [_row(n=100), _row(subgroup_variable="size", subgroup_value="<10 mm", n=60, size_max_mm=10),
            _row(subgroup_variable="size", subgroup_value=">=10 mm", n=40, size_min_mm=10)]
    kept = select_partitions(rows)
    assert sorted(r["n"] for r in kept) == [40, 60]


def test_overall_kept_when_subgroups_do_not_partition():
    rows = [_row(n=100), _row(subgroup_variable="location", subgroup_value="posterior", n=12),
            _row(subgroup_variable="location", subgroup_value="ICA", n=30)]
    kept = select_partitions(rows)
    assert [r["n"] for r in kept] == [100]


def test_timepoints_are_separate_cells():
    rows = [_row(months=6, months_model=6.0), _row(months=12)]
    assert len(select_partitions(rows)) == 2


def _toy_fit():
    rng = np.random.default_rng(3)
    rows = []
    for s in range(60):
        mod = ["coil", "FD", "WEB", "clip"][s % 4]
        base = {"coil": 0.6, "FD": 0.8, "WEB": 0.55, "clip": 0.93}[mod]
        for months in (0, 12):
            p = base * (0.4 if (mod == "FD" and months == 0) else 1.0)
            n = 80
            rows.append(_row(pmid=str(s), modality=mod, family={"coil": "coiling", "FD": "fd", "WEB": "intrasaccular",
                                                                  "clip": "clip"}[mod],
                             timepoint="immediate" if months == 0 else "followup", months=months or None,
                             months_model=float(months), n=n, complete_events=int(rng.binomial(n, p)),
                             mean_size_mm=float(rng.uniform(4, 12)), weight=0.5))
    des = Design.build()
    imp = imputation_means(rows)
    d = build_data(rows, "complete", imp, des)
    m = Model(des).fit(d)
    return {"outcome": "complete", "names": des.names, "beta": m.beta.tolist(), "log_tau": m.log_tau,
            "imputation_means": imp, "family": {"coil": "coiling", "FD": "fd", "WEB": "intrasaccular", "clip": "clip",
                                                "BAC": "coiling", "SAC": "coiling", "FD_coil": "fd",
                                                "intrasaccular_other": "intrasaccular", "coiling_unspecified": "coiling"},
            "evidence": {"FD": {"studies": 15, "aneurysms_weighted": 1200, "pmids": ["1"]}},
            "bootstrap_theta": [m.theta.tolist()] * 3}


def test_predictor_orders_and_bounds():
    pr = Predictor(_toy_fit())
    fd12 = pr.predict("FD", 12, size_mm=7)
    fd0 = pr.predict("FD", 0, size_mm=7)
    assert 0 < fd0["probability"] < fd12["probability"] < 1
    assert fd12["ci95"][0] <= fd12["probability"] <= fd12["ci95"][1]
    lo, hi = fd12["centre_range95"]
    assert lo < fd12["probability"] < hi
    assert fd12["evidence"]["studies"] == 15
    assert "size_mm" not in fd12["assumed_population_average_for"]
    clip = pr.predict("clip", 12)
    assert clip["probability"] > pr.predict("WEB", 12)["probability"]
    assert "size_mm" in clip["assumed_population_average_for"]


@pytest.mark.parametrize("kw,msg", [(dict(modality="laser"), "unknown modality"), (dict(months=-1), "months"),
                                    (dict(size_mm=200), "size_mm")])
def test_predictor_rejects_bad_input(kw, msg):
    pr = Predictor(_toy_fit())
    args = dict(modality="FD", months=12)
    args.update(kw)
    with pytest.raises(ValueError, match=msg):
        pr.predict(**args)


def test_auc_known_values():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 1], [0.5, 0.5]) == 0.5
    assert auc([1, 1], [0.1, 0.2]) is None


# ---- review round 1 ----------------------------------------------------------------------------

import threading
import time
import urllib.error

from outcomes import corpus as corpus_mod
from outcomes import fulltext as fulltext_mod
from outcomes.assemble import assemble
from outcomes.fit import fd_cohort_rows
from outcomes.verify import check_row


@pytest.mark.parametrize("field,value", [("months", "12"), ("complete_n", "78"), ("complete_pct", "78"),
                                         ("n", True), ("adequate_pct", float("nan"))])
def test_malformed_numbers_are_rejected_not_raised(field, value):
    ab = "Complete occlusion in 78 of 100 (78%) at 12 months."
    row = dict(modality="coil", timepoint="followup", n=100, complete_n=78, complete_pct=78, months=12,
               quote="Complete occlusion in 78 of 100 (78%)")
    row[field] = value
    v = check_row(row, ab)
    assert not v.ok and v.reasons == [f"bad_{field}"]


def test_non_string_quote_is_rejected():
    row = dict(modality="coil", timepoint="followup", n=100, complete_n=78, months=12, quote=["78"])
    assert "quote_not_in_abstract" in check_row(row, "78 of 100 at 12 months").reasons


def test_distinct_device_arms_are_both_kept_and_repeats_logged():
    dropped = []
    rows = [_row(device="Pipeline", n=60, complete_events=45), _row(device="Surpass", n=40, complete_events=30),
            _row(device="Surpass", n=40, complete_events=30)]
    kept = select_partitions(rows, dropped)
    assert sorted(r["device"] for r in kept) == ["Pipeline", "Surpass"]
    assert [d["reasons"] for d in dropped] == [["duplicate_overall_row"]]


def test_subgroups_partitioning_the_sum_of_device_arms_replace_them():
    dropped = []
    rows = [_row(device="Pipeline", n=60), _row(device="Surpass", n=40),
            _row(subgroup_variable="size", subgroup_value="<10 mm", n=70, size_max_mm=10),
            _row(subgroup_variable="size", subgroup_value=">=10 mm", n=30, size_min_mm=10)]
    kept = select_partitions(rows, dropped)
    assert sorted(r["n"] for r in kept) == [30, 70]
    assert sorted(d["n"] for d in dropped) == [40, 60]
    assert all(d["reasons"] == ["not_selected_partition"] for d in dropped)


def test_stale_extraction_is_skipped_with_reason(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "999.json").write_text(json.dumps({"pmid": "999", "paper": {"include": True, "rows": []}}))
    (raw / "._999.json").write_bytes(b"\xb0\x00")
    corpus_path = tmp_path / "pubmed.jsonl"
    corpus_path.write_text(json.dumps({"pmid": "1", "abstract": "x", "title": "t"}) + "\n")
    ds = assemble(raw, corpus_path)
    assert ds["papers"] == [{"pmid": "999", "include": False, "reason": "pmid_not_in_corpus"}]


def test_fd_cohort_columns_resolve_by_header_and_unusable_patients_are_counted():
    demo = [[None, "Rupture", "Largest Dimension", "Neck Width", "Dome Height"],
            ["a", 0, 8.0, 3.0, 5.0],   # dome/neck 1.67 -> wide
            ["b", 1, 6.0, 3.0, None],  # neck < 4, dome unknown -> wide unknown
            ["c", "?", 6.0, 5.0, 7.0],  # rupture unknown
            ["d", 0, 90.0, 5.0, 7.0],  # implausible size
            ["e", 0, 7.0, 5.0, 7.0]]   # no follow-up
    fu = [[None, "Months to FU 1 ", "FU1 100% occluded?"], ["a", 6, 1], ["b", 7, 0], ["c", 6, 1], ["d", 6, 1]]
    rows, excluded = fd_cohort_rows(demo, fu)
    assert [(r["wide_neck"], r["ruptured"], r["occluded"]) for r in rows] == [(1.0, False, 1), (None, True, 0)]
    assert excluded == {"rupture_unknown": 1, "size_or_months_out_of_range": 1, "no_first_followup": 1}
    with pytest.raises(ValueError, match="missing columns"):
        fd_cohort_rows([[None, "Rupture"]], fu)


def test_fulltext_requests_are_spaced_across_threads(monkeypatch):
    monkeypatch.setattr(fulltext_mod, "MIN_INTERVAL_S", 0.05)
    monkeypatch.setattr(fulltext_mod, "_last_request", [0.0])
    stamps = []

    def worker():
        fulltext_mod._wait_turn()
        stamps.append(time.monotonic())

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    stamps.sort()
    assert min(b - a for a, b in zip(stamps, stamps[1:])) >= 0.045


def test_permanent_http_errors_are_not_retried(monkeypatch):
    calls = []

    def boom(url, timeout):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "nf", {}, None)

    monkeypatch.setattr(corpus_mod.urllib.request, "urlopen", boom)
    monkeypatch.setattr(corpus_mod.time, "sleep", lambda s: None)
    with pytest.raises(urllib.error.HTTPError):
        corpus_mod._get("https://example.invalid/x", {"a": 1})
    assert len(calls) == 1 and "tool=seldinger-outcomes" in calls[0]


def test_retryable_http_errors_back_off(monkeypatch):
    sleeps, calls = [], []

    def flaky(url, timeout):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(url, 503 if len(calls) == 1 else 429, "busy", {}, None)

        class R:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                pass

            def read(self):
                return b"ok"

        return R()

    monkeypatch.setattr(corpus_mod.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(corpus_mod.time, "sleep", sleeps.append)
    assert corpus_mod._get("https://example.invalid/x", {}) == b"ok"
    assert sleeps == [2, 4]


def test_fd_cohort_empty_sheet_is_a_clear_error():
    with pytest.raises(ValueError, match="sheet is empty"):
        fd_cohort_rows([], [[None, "Months to FU 1", "FU1 100% occluded?"]])


def test_dropped_rows_name_the_partition_that_was_kept():
    dropped = []
    rows = [_row(n=100), _row(subgroup_variable="size", subgroup_value="<10 mm", n=60, size_max_mm=10),
            _row(subgroup_variable="size", subgroup_value=">=10 mm", n=40, size_min_mm=10)]
    select_partitions(rows, dropped)
    assert [(d["n"], d["kept_partition"]) for d in dropped] == [(100, "size")]
