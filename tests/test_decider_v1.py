"""v1 pieces: study context, group loss bookkeeping, open patient cohorts, group temperature."""
import numpy as np
from scipy.special import logit

from outcomes.decider import ipd_open
from outcomes.decider.remote_train import cohort_batches, group_table
from outcomes.decider.score import fit_temperature_groups
from outcomes.decider.state import REFERENCE_STUDY, full_state, request, study_text


# ---------------------------------------------------------------- study context
def test_study_text_full_and_partial():
    t = study_text({"design": "prospective", "multicenter": True, "year": 2021, "scale": "OKM"})
    assert t == ("Outcome assessment: multicentre prospective study; published 2021; occlusion graded on the "
                 "O'Kelly-Marotta scale")
    assert study_text({"design": "retrospective"}) == "Outcome assessment: retrospective series"
    assert study_text({"design": "multicenter", "scale": "other"}) == "Outcome assessment: multicentre study"
    assert study_text({"scale": "unspecified"}) == ""
    assert study_text(None) == ""


def test_request_appends_study_line_only_when_given():
    a = {"size_mm": 7.0}
    plain = request(a, [("complete", "FD", 12, None)])["state"]
    ref = request(a, [("complete", "FD", 12, None)], REFERENCE_STUDY)["state"]
    assert "Outcome assessment" not in plain
    assert ref.startswith(plain) and ref.endswith("Raymond-Roy scale")
    assert full_state(a, None) == plain


# ---------------------------------------------------------------- group loss bookkeeping
def _ex(cohort, i, keys, obs):
    return {"id": f"{cohort}|{i}", "cohort": cohort, "obs": {k: obs[k] for k in keys}}


def test_group_table_shares_ids_within_cohort_and_question():
    o = {"a": {"y": 30, "n": 40, "w": 0.5}, "b": {"y": 1, "n": 1, "w": 1.0}}
    exs = [_ex("c1", 0, ["a"], o), _ex("c1", 1, ["a"], o), _ex("c2", 0, ["a"], o),
           {"id": "pat7", "obs": {"b": o["b"]}}]
    gids, table = group_table(exs, lambda i: list(exs[i]["obs"]))
    assert gids[0] == gids[1] != gids[2]
    assert len(table) == 3
    rate, ne, w = table[gids[0][0]]
    assert abs(rate - 30.5 / 41) < 1e-12 and ne == 40 and w == 0.5
    assert table[gids[3][0]] == (1.0, 1.0, 1.0)  # a real patient: its own outcome, n = 1


def test_group_table_caps_n():
    exs = [_ex("big", 0, ["a"], {"a": {"y": 400, "n": 900}})]
    _, table = group_table(exs, lambda i: ["a"])
    assert table[0][1] == 100


def test_cohort_batches_never_split_a_cohort():
    exs = [{"id": f"c{c}|{j}", "cohort": f"c{c}"} for c in range(30) for j in range(c % 7 + 1)]
    lengths = [100 + (i % 13) for i in range(len(exs))]
    seen = []
    for b in cohort_batches(exs, lengths, budget=1500, shuffle=True):
        seen += b
        cohorts = {exs[i]["cohort"] for i in b}
        for c in cohorts:
            assert all(i in b for i, e in enumerate(exs) if e["cohort"] == c)
    assert sorted(seen) == list(range(len(exs)))


# ---------------------------------------------------------------- open cohorts
NAMBU_HDR = ("No", "Sex", "Age", "Location 1", "Location 2", "Max size", "Neck width", "Ruptured",
             "Baloon-assisted", "Stent-assisted", "MRRC", "VER", "Re-treatment", "Recurrence type")


def test_nambu_rows_become_immediate_questions():
    rows = [NAMBU_HDR,
            (1, "F", 64, "BA tip", "BA", 7.3, 4.5, "Yes", "No", "Yes", "3a", 20.1, "No", 0),
            (2, "M", 55, "IC-PC", "ICA", 5.0, 3.0, "No", "Yes", "No", "1", 25.0, "No", 0),
            (3, "M", 55, "IC-PC", "ICA", 5.0, 3.0, "No", "No", "No", None, 25.0, "No", 0)]
    out = ipd_open.nambu(rows)
    assert len(out) == 2
    a, b = out
    assert set(a["obs"]) == {"complete|SAC|0", "adequate|SAC|0"}
    assert a["obs"]["complete|SAC|0"]["y"] == 0 and a["obs"]["adequate|SAC|0"]["y"] == 0
    assert a["aneurysm"]["circulation"] == "posterior" and a["aneurysm"]["bifurcation"] is True
    assert a["aneurysm"]["ruptured"] is True and a["aneurysm"]["sex"] == "female"
    assert set(b["obs"]) == {"complete|BAC|0", "adequate|BAC|0"}
    assert b["obs"]["complete|BAC|0"]["y"] == 1
    assert "single-centre retrospective series" in b["request"]["state"]
    assert all(o["n"] == 1 for o in b["obs"].values())


def test_umeda_grades_and_followup():
    hdr = ["Group", "age", "sex", "Angio f/u", "AN Location", None, "AN Location", "coil", "coil"] + [None] * 8 + \
          ["CAG immediate", "CAGf/u", "DSA_result", None, "Maximum Size", "Neck Width"]
    row = ["Recurrence", 66, "F", 6, "Acom", "Acom", "BT", "Bare", "Bare"] + [None] * 8 + \
          ["NR", "BF", "BF", None, 6.29, 2.53]
    (ex,) = ipd_open.umeda([hdr, row])
    assert ex["obs"]["complete|coil|0"]["y"] == 0 and ex["obs"]["adequate|coil|0"]["y"] == 1
    assert ex["obs"]["adequate|coil|6"]["y"] == 0
    assert ex["aneurysm"]["ruptured"] is False and ex["aneurysm"]["bifurcation"] is True


def test_celik_modalities_and_timepoints():
    hdr = ["Patient ID", "Sex (Male/Female)", "Age (years)", "Aneurysm size (mm)", "Neck width (mm)", "D/N Ratio",
           "Method", "Immediate RROC after intervention", "Mid-term FU interval (months)", "Mid-term RROC",
           "Long-term FU Interval (months)", "Long-term RROC"]
    rows = [hdr, [1, "F", 60, 6.1, 4.0, 1.5, "WEB SL 6x3", 3, 6, 1, None, None],
            [2, "M", 70, 9.6, 5.5, 1.7, "Coiling + Stent", 1, 1, 1, 21, 2],
            [3, "M", 70, 9.6, 5.5, 1.7, "Coiling", 2, None, None, None, None]]
    a, b, c = ipd_open.celik(rows)
    assert set(a["obs"]) == {"complete|WEB|0", "adequate|WEB|0", "complete|WEB|6", "adequate|WEB|6"}
    assert a["obs"]["complete|WEB|0"]["y"] == 0 and a["obs"]["complete|WEB|6"]["y"] == 1
    assert "WEB SL 6x3" in a["request"]["questions"]["complete|WEB|6"]["instructions"]
    assert b["obs"]["complete|SAC|21"]["y"] == 0 and b["obs"]["adequate|SAC|21"]["y"] == 1
    assert set(c["obs"]) == {"complete|coil|0", "adequate|coil|0"}
    assert a["aneurysm"]["location"] == "basilar tip" and a["aneurysm"]["circulation"] == "posterior"


# ---------------------------------------------------------------- temperature on observed cohort rates
def test_group_temperature_recovers_scale():
    rng = np.random.default_rng(0)
    exs, m = [], {}
    for c in range(60):
        p = rng.uniform(0.2, 0.9)
        n = 80
        y = rng.binomial(n, p)
        for j in range(6):
            i = f"c{c}|{j}"
            exs.append({"id": i, "cohort": f"c{c}", "obs": {"k": {"y": int(y), "n": n, "w": 1.0}}})
            m[i] = {"k": float(logit(p)) * 2.5}  # margins 2.5x too sharp
    T = fit_temperature_groups(exs, m)
    assert 2.0 < T < 3.1


# ---------------------------------------------------------------- patient tables: deterministic verification
from outcomes.decider.patient_tables import _norm, check_patient, number_in_text  # noqa: E402

TEXT = _norm("[TABLE] Case | Age | Sex | Size (mm) | Neck (mm) | Location\nCase 1 | 83 | Male | 8.2 | 6.1 | MCA\n"
             "[TABLE] Coil | RROC\nCase 1 | AP | NR\nAt 6 months the aneurysm showed complete occlusion.")


def _pt(**kw):
    p = {"case": "Case 1", "age": 83, "sex": "M", "size_mm": 8.2, "neck_mm": 6.1, "treatment": "SAC",
         "outcomes": [{"months": 0, "scale": "RR", "grade": "NR", "complete": False, "adequate": True}],
         "evidence": "Case 1 | 83 | Male | 8.2 | 6.1 | MCA; Case 1 | AP | NR"}
    p.update(kw)
    return p


def test_number_in_text_exact_tokens():
    assert number_in_text(8.2, TEXT) and number_in_text(83, TEXT) and number_in_text(None, TEXT)
    assert not number_in_text(8.3, TEXT) and not number_in_text(2, TEXT.replace("8.2", "x"))


def test_check_patient_admits_verbatim_row():
    ok, why = check_patient(_pt(), TEXT)
    assert ok, why


def test_check_patient_rejects_invented_numbers_and_evidence():
    assert check_patient(_pt(size_mm=9.4), TEXT) == (False, "number_size_mm")
    assert check_patient(_pt(evidence="Case 1 | 83 | Male | 9.9 | 6.1"), TEXT) == (False, "evidence")
    assert check_patient(_pt(treatment="stent"), TEXT) == (False, "treatment")
    assert check_patient(_pt(size_mm=None), TEXT) == (False, "size")


def test_check_patient_drops_non_occlusion_or_inconsistent_grades():
    bad = [{"months": 0, "scale": "text", "grade": "mRS 2", "complete": False, "adequate": False},
           {"months": 0, "scale": "RR", "grade": "NR", "complete": True, "adequate": False}]
    assert check_patient(_pt(outcomes=bad), TEXT) == (False, "outcomes")
    mixed = bad + [{"months": 6, "scale": "text", "grade": "complete occlusion", "complete": True, "adequate": True}]
    p = _pt(outcomes=mixed, evidence="Case 1 | 83 | Male | 8.2 | 6.1 | MCA; "
                                      "At 6 months the aneurysm showed complete occlusion.")
    assert check_patient(p, TEXT) == (True, "ok") and len(p["outcomes"]) == 1


def test_grade_labels_read_the_scale_not_the_reader():
    from outcomes.decider.patient_tables import grade_labels
    assert grade_labels("RR", "Class I") == (True, True) and grade_labels("RR", "2") == (False, True)
    assert grade_labels("RR", "IIIb") == (False, False) and grade_labels("RR", "RROC 1") == (True, True)
    assert grade_labels("OKM", "C2") == (False, True) and grade_labels("OKM", "D") == (True, True)
    assert grade_labels("OKM", "A3") == (False, False)
    assert grade_labels("RR", "Re-Tx.") is None and grade_labels("text", "complete occlusion") is None


def test_check_patient_fixes_labels_from_grade_and_treatment_from_device():
    text = TEXT + " c2 solitaire"
    p = _pt(treatment="coil", device="Solitaire", evidence="Case 1 | 83 | Male | 8.2 | 6.1 | MCA; c2 solitaire",
            outcomes=[{"months": 0, "scale": "OKM", "grade": "C2", "complete": False, "adequate": False}])
    assert check_patient(p, text) == (True, "ok")
    assert p["treatment"] == "SAC" and p["outcomes"][0]["adequate"] is True
    assert check_patient(_pt(treatment="SAC", device="Pipeline"), TEXT) == (False, "device")
    assert check_patient(_pt(shape="dissecting"), TEXT) == (False, "shape")
    q = _pt(shape="fusiform")
    assert check_patient(q, TEXT) == (True, "ok") and q["neck_mm"] is None


def test_paper_patients_become_examples_with_location_and_study():
    from outcomes.decider.patient_tables import examples
    pts = [{**_pt(location="Basilar tip", ruptured=False), "pmid": "111", "idx": 0},
           {**_pt(location="PCom"), "pmid": "111", "idx": 1},
           {**_pt(), "pmid": "35764798", "idx": 0}]  # Celik's own file is the external test: never from tables
    rows = [{"pmid": "111", "design": "prospective", "multicenter": True, "year": 2019}]
    ex = examples(pts, rows)
    assert [e["id"] for e in ex] == ["papers|111:0", "papers|111:1"]
    a0, a1 = ex[0]["aneurysm"], ex[1]["aneurysm"]
    assert a0["circulation"] == "posterior" and a0["bifurcation"] is True and a0["ruptured"] is False
    assert a1["circulation"] == "anterior" and a1["bifurcation"] is False
    assert ex[0]["study"] == {"design": "prospective", "multicenter": True, "year": 2019, "scale": "RR"}
    assert set(ex[0]["obs"]) == {"complete|SAC|0", "adequate|SAC|0"}
    assert ex[0]["obs"]["adequate|SAC|0"]["y"] == 1 and ex[0]["obs"]["complete|SAC|0"]["y"] == 0


def test_row_local_checks():
    # size present elsewhere in the paper but not in this patient's row
    text = _norm("Case 2 | 61 | F | 5.0 | NR\nIn another series a 7.5 mm aneurysm was described.")
    p = {"case": "Case 2", "size_mm": 7.5, "treatment": "coil", "evidence": "Case 2 | 61 | F | 5.0 | NR",
         "outcomes": [{"months": 0, "scale": "RR", "grade": "NR", "complete": False, "adequate": True}]}
    assert check_patient(dict(p), text) == (False, "size_not_in_row")
    # follow-up months must be stated in the row; years count when written as years
    from outcomes.decider.patient_tables import months_in_row
    from outcomes.decider.patient_tables import months_stated
    paper = _norm("Angiography was performed at 6 months. Case 22 | A2 | D, 30")
    assert months_stated(6, _norm("A2 | D, 6"), paper) and months_stated(6, _norm("A2 | D"), paper)
    assert not months_stated(1, _norm("A2 | D, 30"), paper)
    assert months_stated(24, _norm("complete occlusion at 2 years"), paper)
    assert months_stated(12, _norm("twelve months later complete"), paper)
    assert not months_stated(24, _norm("2 | D"), paper)


def test_months_ignore_grade_cells_and_read_days():
    from outcomes.decider.patient_tables import months_stated
    paper = _norm("Follow-up Raymond-Roy grade | angiography follow-up [day]")
    # the only '1' in the row is the follow-up grade itself: not a time
    assert not months_stated(1, _norm("2 | 42 | female | 11 | 5.1 | ct angiography | 1"), paper, ("1",))
    # 30 days of follow-up is one month
    assert months_stated(1, _norm("22 | f | 58 | A2 | D, 30"), paper, ("a2", "d"))
    assert months_stated(6, _norm("3 | B3 | D, 183"), paper, ("b3", "d"))


def test_group_table_real_weight_only_scales_real_patients():
    exs = [{"id": "c|0", "cohort": "c", "obs": {"a": {"y": 3, "n": 4, "w": 0.5}}},
           {"id": "pat", "obs": {"a": {"y": 1, "n": 1, "w": 1.0}}}]
    _, t = group_table(exs, lambda i: ["a"], real_weight=20.0)
    assert t[0][2] == 0.5 and t[1][2] == 20.0


def test_tabpfn_rows_keep_real_patients_and_draw_cohort_labels():
    from outcomes.decider.tabpfn_baseline import training_rows
    a = {"size_mm": 6.0}
    syn = [{"id": f"c|{i}", "cohort": "c", "aneurysm": a, "obs": {"complete|coil|0": {"y": 90, "n": 100}},
            "weights": {"complete|coil|0": 1.0}} for i in range(400)]
    real = [{"id": "p", "aneurysm": a, "obs": {"complete|FD|6": {"y": 0, "n": 1}}}]
    X, y, c = training_rows(syn + real, context=201)
    assert c == {"real": 1, "synthetic": 200} and X.shape[0] == 201 and y[0] == 0
    assert 0.8 < y[1:].mean() <= 1.0


def test_post_procedure_mode():
    from outcomes.decider.ipd_open import post_procedure
    from outcomes.decider.state import request as req
    r = req({"size_mm": 6.0}, [("complete", "coil", 0, None), ("adequate", "coil", 0, None),
                               ("complete", "coil", 6, None), ("adequate", "coil", 6, None)])
    ex = {"id": "u|1", "pmid": "1", "source": "umeda", "aneurysm": {"size_mm": 6.0}, "study": {"design": "retrospective"},
          "request": r, "obs": {"complete|coil|0": {"y": 0, "n": 1}, "adequate|coil|0": {"y": 1, "n": 1},
                                "complete|coil|6": {"y": 1, "n": 1}, "adequate|coil|6": {"y": 1, "n": 1}}}
    post = post_procedure(ex)
    assert post["id"] == "u|1|post" and post["aneurysm"]["immediate_class"] == 2
    assert set(post["obs"]) == set(post["request"]["questions"]) == {"complete|coil|6", "adequate|coil|6"}
    assert "End-of-procedure angiogram: neck remnant (Raymond-Roy class 2)" in post["request"]["state"]
    assert "immediate_class" not in ex["aneurysm"]  # the pre-procedure example is untouched
    no_fu = {**ex, "obs": {k: v for k, v in ex["obs"].items() if k.endswith("|0")}}
    assert post_procedure(no_fu) is None


def test_enrichment_check_and_state():
    from outcomes.decider.patient_tables import _norm, check_enrichment
    from outcomes.decider.state import aneurysm_state
    text = _norm("Case 3: 62-year-old smoker, 7 mm PCoM aneurysm with the PCoM arising from the neck; packing density 28%. "
                 "Case 4: 50 F, hypertension.")
    p = {"case": "Case 3", "evidence": "Case 3: 62-year-old smoker, 7 mm PCoM aneurysm"}
    c = {"case": "Case 3", "smoker": True, "branch_involved": True, "packing_density_pct": 28, "hypertension": True,
         "quotes": {"smoker": "Case 3: 62-year-old smoker", "branch_involved": "PCoM arising from the neck",
                    "packing_density_pct": "packing density 28%", "hypertension": "Case 4: 50 F, hypertension"}}
    got = check_enrichment(c, p, text)
    assert got.get("smoker") is True and "hypertension" not in got  # another patient's quote is rejected
    assert got.get("packing_density_pct") in (None, 28)
    s = aneurysm_state({"size_mm": 7, "branch_involved": True, "smoker": True, "packing_density_pct": 28})
    assert "Branch involvement" in s and "Risk factors: smoker" in s and "packing" not in s  # procedural only post
    s2 = aneurysm_state({"size_mm": 7, "immediate_class": 1, "packing_density_pct": 28})
    assert "Coil packing density: 28%" in s2


def test_enrichment_single_patient_paper():
    from outcomes.decider.patient_tables import _norm, check_enrichment
    text = _norm("A 7 mm PCoM aneurysm with the PCoM arising from the neck was coiled.")
    c = {"case": "1", "branch_involved": True, "quotes": {"branch_involved": "PCoM arising from the neck"}}
    p = {"case": "1", "evidence": "A 7 mm PCoM aneurysm"}
    assert check_enrichment(c, p, text) == {}
    assert check_enrichment(c, p, text, single=True) == {"branch_involved": True}


def test_enrichment_rejects_ambiguous_table_cells():
    from outcomes.decider.patient_tables import _norm, check_enrichment
    row = "| 15 | Elective | ICA | 8 | 4 | 1.7 | 7×13 | 3 | No | No | I |"
    text = _norm("Packing density (%) per case. " + row + " | 16 | ICA | 1 PED | Re-Tx. | 4 | 31 |")
    p = {"case": "15", "evidence": row}
    c = {"case": "15", "device_count": 1, "prior_treatment": False, "hypertension": False,
         "quotes": {"device_count": row, "prior_treatment": row, "hypertension": row}}
    assert check_enrichment(c, p, text) == {}
    row2 = "| 16 | ICA | 1 PED | Re-Tx. | 4 | 31 |"
    c2 = {"case": "16", "device_count": 1, "prior_treatment": True, "packing_density_pct": 31,
          "quotes": {k: row2 for k in ("device_count", "prior_treatment", "packing_density_pct")}}
    assert check_enrichment(c2, {"case": "16", "evidence": row2, "treatment": "FD_coil"}, text) == {
        "device_count": 1, "packing_density_pct": 31}  # a Re-Tx. cell may be the outcome: not prior treatment
    assert "packing_density_pct" not in check_enrichment(c2, {"case": "16", "evidence": row2, "treatment": "FD"}, text)


def test_fredjr_parser():
    from outcomes.decider.ipd_open import fredjr
    t1 = [["A No."], ["1", "1", "MCA bifur", "S", "7", "4", "2.6/1.5", "2526", "N/N", "ASA"],
          ["2", "2", "ACA A1", "B", "NA", "NA", "2.9/2.6", "3019", "Y/N", "ASA"],
          ["3", "3", "PCA P2", "D", "6", "NA", "2/2", "3014", "Y/N", "ASA"]]
    t2 = [["A No."], ["1", "1", "incidental, regrowth after previous coiling", "-", "-"], ["2", "2", "incidental", "-", "-"],
          ["3", "3", "initially SAH", "-", "-"]]
    t3 = [["A No."], ["1", "1", "0", "C/D1/c.f./-", "x"], ["2", "2", "0", "D/D/D/D", "x"], ["3", "3", "0", "B3/D C/-/A", "x"]]
    out = fredjr(t1, t2, t3)
    assert [e["id"] for e in out] == ["fredjr|1", "fredjr|3"]  # blister without size skipped
    a, obs = out[0]["aneurysm"], out[0]["obs"]
    assert a["prior_treatment"] and a["ruptured"] is False and a["bifurcation"] and a["circulation"] == "anterior"
    assert obs == {"complete|FD|6": {"y": 0, "n": 1, "w": 1.0}, "adequate|FD|6": {"y": 1, "n": 1, "w": 1.0},
                   "complete|FD|12": {"y": 1, "n": 1, "w": 1.0}, "adequate|FD|12": {"y": 1, "n": 1, "w": 1.0}}
    b = out[1]
    assert "ruptured" not in b["aneurysm"] and b["aneurysm"]["notes"] == ["dissecting aneurysm"]
    assert set(b["obs"]) == {"complete|FD_coil|6", "adequate|FD_coil|6", "complete|FD_coil|36", "adequate|FD_coil|36"}
    assert b["obs"]["adequate|FD_coil|36"]["y"] == 0


def test_fd_cohort_second_followup_on_real_workbook():
    from pathlib import Path
    import pytest
    from outcomes.decider import ipd
    import os
    from outcomes.storage import subdir
    if not os.environ.get("OUTCOMES_DATA_ROOT"):
        pytest.skip("OUTCOMES_DATA_ROOT not set")
    path = Path(subdir("ipd")) / "fd_database.xlsx"
    if not path.exists():
        pytest.skip("FD workbook not mounted")
    pts, _ = ipd.load(path)
    later = [p for p in pts if p["later"]]
    assert later and all(p["later"][0][0] > p["months"] for p in later)
    assert all(y in (0, 1) for p in later for _, y in p["later"])
