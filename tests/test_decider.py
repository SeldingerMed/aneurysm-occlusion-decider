import math

import numpy as np
import pytest

from outcomes.decider import ipd, metrics, tabular
from outcomes.decider.state import aneurysm_state, occlusion_question, question_key, request, size_band
from outcomes.decider.synth import Teacher, build_examples, sample_patient, split_of, spread


# ---------------------------------------------------------------- state and questions
def test_state_omits_unknown_fields():
    s = aneurysm_state({"ruptured": False})
    assert "unruptured" in s
    for absent in ("diameter", "Neck", "Location", "age", "sex"):
        assert absent not in s


def test_state_numbers_carry_units_and_bands():
    s = aneurysm_state({"size_mm": 11.4, "dome_mm": 9.7, "neck_mm": 6.1, "location": "internal carotid artery",
                        "circulation": "anterior", "bifurcation": False, "age": 62, "sex": "female"})
    assert "11.4 mm (large, 10-24.9 mm)" in s
    assert "6.1 mm (wide neck)" in s
    assert "Dome-to-neck ratio: 1.59 (<2" in s
    assert "internal carotid artery (anterior circulation, sidewall aneurysm)" in s
    assert "62 years" in s and "female" in s


def test_narrow_neck_requires_ratio_at_least_two():
    assert "narrow neck" in aneurysm_state({"neck_mm": 3.0, "dome_mm": 7.0})
    assert "wide neck" in aneurysm_state({"neck_mm": 3.0, "dome_mm": 5.0})


@pytest.mark.parametrize("mm,band", [(2.0, "very small"), (5, "small"), (8, "medium"), (12, "large"), (30, "giant")])
def test_size_band(mm, band):
    assert size_band(mm).startswith(band)


def test_question_schema_matches_decider_noul():
    q = occlusion_question("complete", "FD", 12, "Pipeline Embolization Device")
    assert q["type"] == "noul" and set(q["criteria"]) == {"true", "false"}
    assert "12 months" in q["instructions"] and "Pipeline" in q["instructions"]
    assert "end of the procedure" in occlusion_question("adequate", "coil", 0)["instructions"]
    with pytest.raises(ValueError):
        occlusion_question("complete", "laser", 6)
    with pytest.raises(ValueError):
        occlusion_question("cured", "FD", 6)


def test_request_one_question_per_ask():
    r = request({"size_mm": 8}, [("complete", "FD", 12, None), ("complete", "WEB", 12, None)])
    assert set(r["questions"]) == {question_key("complete", "FD", 12), question_key("complete", "WEB", 12)}


# ---------------------------------------------------------------- synthetic patients
def test_spread_matches_rate_and_keeps_order():
    etas = np.array([-2.0, -0.5, 0.0, 1.0, 3.0])
    for rate in (0.03, 0.4, 0.97):
        p = spread(rate, etas)
        assert abs(p.mean() - rate) < 1e-6
        assert np.all(np.diff(p) > 0)


def _row(pmid, modality="FD", n=40, y=30, months=12, **kw):
    fam = {"FD": "fd", "coil": "coiling", "WEB": "intrasaccular"}[modality]
    cov = {"log_size": None, "ruptured": None, "posterior": None, "wide_neck": None, "bifurcation": None}
    cov.update(kw.pop("cov", {}))
    r = {"pmid": pmid, "modality": modality, "family": fam, "n": n, "complete_events": y, "adequate_events": None,
         "months_model": months, "timepoint": "immediate" if months == 0 else "followup", "weight": 1.0,
         "cov": cov, "device": None, "arm": f"{modality} overall", "location": "mixed", "subgroup_variable": None,
         "subgroup_value": None, "mean_size_mm": None, "size_min_mm": None, "size_max_mm": None}
    r.update(kw)
    return r


def _rows():
    rows = []
    for i in range(60):
        mod = ["FD", "coil", "WEB"][i % 3]
        rows.append(_row(f"{1000 + i}", mod, n=30 + i, y=10 + (i % 17), months=[0, 6, 12][i % 3],
                         mean_size_mm=4 + i % 9, cov={"log_size": math.log(4 + i % 9), "ruptured": (i % 4) / 4}))
    return rows


def test_examples_preserve_cohort_rate_and_split_by_study():
    rows = _rows()
    teachers = {o: Teacher.fit(rows, "complete") for o in ("complete", "adequate")}
    ex = build_examples(rows, teachers, seed=3)
    by_cohort = {}
    for e in ex:
        assert e["split"] == split_of(e["pmid"])
        for k, t in e["targets"].items():
            by_cohort.setdefault((e["cohort"], k), []).append(t)
            assert 0 < t < 1
    for (cohort, k), ts in by_cohort.items():
        r = rows[next(e["row_index"][k] for e in ex if e["cohort"] == cohort)]
        rate = (r["complete_events"] + 0.5) / (r["n"] + 1)
        assert abs(np.mean(ts) - rate) < 1e-5


def test_examples_deterministic():
    rows = _rows()
    teachers = {o: Teacher.fit(rows, "complete") for o in ("complete", "adequate")}
    a = build_examples(rows, teachers, seed=1)
    b = build_examples(rows, teachers, seed=1)
    assert [x["id"] for x in a] == [x["id"] for x in b]
    assert [x["request"]["state"] for x in a] == [x["request"]["state"] for x in b]


def test_unreported_covariates_stay_out_of_state():
    rng = np.random.default_rng(0)
    a, tc = sample_patient(_row("1", "coil"), rng)
    assert a == {} and all(v is None for v in tc.values())
    s = aneurysm_state(a)
    assert "diameter" not in s and "Rupture" not in s


def test_reported_subgroup_reaches_state():
    rng = np.random.default_rng(0)
    a, _ = sample_patient(_row("1", "coil", subgroup_variable="neck", subgroup_value="<=4 mm"), rng)
    assert "Neck group: <=4 mm" in aneurysm_state(a)


def test_sampled_size_tracks_reported_mean():
    rng = np.random.default_rng(0)
    r = _row("1", mean_size_mm=10.0)
    sizes = [sample_patient(r, rng)[0]["size_mm"] for _ in range(4000)]
    assert abs(np.mean(sizes) - 10.0) < 0.4


def test_split_is_stable():
    assert split_of("12345") == split_of("12345")
    counts = {s: 0 for s in ("train", "val", "test")}
    for i in range(5000):
        counts[split_of(str(i))] += 1
    assert 0.75 < counts["train"] / 5000 < 0.85 and 0.1 < counts["test"] / 5000 < 0.16


# ---------------------------------------------------------------- external cohort
def _workbook(extra=()):
    demo = [(None, "Device", "Age", "Gender (M=1F=2)", "Rupture", "Dome Height", "Neck Width", "Largest Dimension"),
            ("PL1", 1, 62, 2, 0, 9.7, 6.1, 11.4), ("SS1", 0, 70, 1, 1, 4.0, 3.0, 5.0),
            ("SS2", 1, 50, 1, 0, 4.0, 3.0, 5.0), ("XX1", 1, 50, 1, 0, 4.0, 3.0, 5.0), *extra]
    fu = [(None, "Months to FU 1 ", "FU1 100% occluded?"), ("PL1", 8, 1), ("SS1", 6, 0), ("SS2", 6, 0), ("XX1", 6, 1)]
    return demo, fu


def test_ipd_device_from_index_and_consistency():
    pts, excl = ipd.patients(*_workbook())
    assert [p["id"] for p in pts] == ["PL1", "SS1"]
    assert pts[0]["device"].startswith("Pipeline") and pts[1]["device"].startswith("Surpass")
    assert excl == {"device_code_disagrees_with_index": 1, "unknown_device_prefix": 1}
    q = next(iter(pts[0]["request"]["questions"].values()))
    assert "8 months" in q["instructions"] and "flow diverter" in q["instructions"]


def test_ipd_without_demographics():
    pts, _ = ipd.patients(*_workbook(), with_demographics=False)
    assert all("age" not in p["aneurysm"] and "sex" not in p["aneurysm"] for p in pts)


# ---------------------------------------------------------------- metrics
def test_auc_known_values():
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert metrics.auc([1, 1], [0.2, 0.3]) is None


def test_recalibration_of_calibrated_predictions():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = rng.random(20000) < p
    r = metrics.logistic_recal(y, p)
    assert abs(r["slope"] - 1) < 0.06 and abs(r["citl"]) < 0.05


def test_row_scores_zero_deviance_when_exact():
    s = metrics.row_scores([10, 30], [20, 40], [1, 1], [0.5, 0.75])
    assert s["deviance_per_aneurysm"] < 1e-9 and s["weighted_mae"] < 1e-12


def test_temperature_recovered():
    rng = np.random.default_rng(1)
    m = rng.normal(0, 3, 5000)
    t = 1 / (1 + np.exp(-m / 2.0))
    assert abs(metrics.fit_temperature(m, t, np.ones_like(m)) - 2.0) < 0.05


# ---------------------------------------------------------------- tabular baseline
def test_tabular_features_and_fit():
    rows = _rows()
    teachers = {o: Teacher.fit(rows, "complete") for o in ("complete", "adequate")}
    ex = build_examples(rows, teachers)
    X, y, w = tabular.design(ex)
    assert X.shape[1] == len(tabular.FEATURES) and len(y) == len(w) == 2 * sum(len(e["targets"]) for e in ex)
    clf = tabular.fit(ex)
    p = tabular.predict(clf, {"size_mm": 6.0}, question_key("complete", "FD", 12))
    assert 0 < p < 1
