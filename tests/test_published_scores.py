from outcomes.decider.published import abc, auc, dianes, fdss, features, he2023, last_followup, ogilvy


def _f(**kw):
    base = {"size": 5.0, "neck": 3.0, "age": 50, "male": False, "ruptured": False, "fusiform": False, "prior": False,
            "smoker": True, "branch": None, "branch_proxy": False, "pdr": None, "nr": None, "coil": False,
            "c6": False, "rr": None, "months": 12.0}
    return {**base, **kw}


def test_published_rules_match_papers():
    # DIANES Table 2 extremes: -24 (every unfavorable item) and +4 (male only)
    worst = _f(prior=True, branch=True, size=12.0, nr=1.5, pdr=1.5)
    assert dianes(worst) == -24 and dianes(_f(male=True)) == 4
    # FDSS (oriented so higher predicts occlusion): Raymond 3 + age>=60 + size>=15 + branch = 6
    assert fdss(_f(rr=3, age=65, size=16.0, branch=True)) == -6
    # ABC: age 70-79 = 2, branch 2, never smoker 1
    assert abc(_f(age=72, branch=True, smoker=False)) == -5
    # Ogilvy: size >10 (2) + rupture (2) + RR3 (2)
    assert ogilvy(_f(size=11.0, ruptured=True, rr=3)) == -6
    # He 2023: Dmax + 2 x RR II/III + 6 x ruptured
    assert he2023(_f(size=8.0, rr=2, ruptured=True)) == -16
    # branch proxy only applies when asked and the cohort has no branch field
    assert dianes(_f(branch_proxy=True)) == 0 and dianes(_f(branch_proxy=True), proxy=True) == -8


def test_auc_ties_and_last_followup():
    assert auc([1, 0, 1, 0], [1, 1, 1, 1]) == 0.5
    assert auc([1, 1, 0], [3, 2, 1]) == 1.0
    recs = [{"cohort": "fredjr", "pid": "1", "key": f"complete|FD|{m}", "y": y, "aneurysm": {}, "raw": {}}
            for m, y in ((6, 0), (24, 1), (12, 0))]
    (r,) = last_followup(recs, "fredjr", "complete")
    assert r["key"].endswith("|24") and r["y"] == 1


def test_fredjr_features_from_spreadsheet_row():
    rec = {"cohort": "fredjr", "key": "complete|FD|12", "aneurysm": {"size_mm": 7.0, "neck_mm": 3.0},
           "raw": {"PV Size p/d, (mm)": "2.6/1.5", "Coil/ PTA": "Y/N", "Location": "MCA bifur",
                   "Clinical Presentation": "initially SAH, regrowth after coiling"}}
    f = features(rec)
    assert abs(f["pdr"] - 2.6 / 1.5) < 1e-9 and abs(f["nr"] - 3.0 / 2.05) < 1e-9
    assert f["coil"] and f["branch_proxy"] and f["prior"] and not f["ruptured"]


def test_nambu_scores_use_stent_ver_and_mrrc():
    from outcomes.decider.published import aoki, mrrc
    rec = {"cohort": "nambu", "key": "adequate|SAC|12", "aneurysm": {"size_mm": 12.0, "ruptured": True,
           "immediate_class": 3}, "raw": {"MRRC": "3b", "VER": 6.0, "stent": True}}
    f = features(rec)
    assert ogilvy(f) == -(2 + 2 - 1 + 2)            # size, rupture, stent -1, RR3
    assert aoki(f) == -(2 + 1 + 2 + 2)              # rupture, >=7 mm, not class I, VER <8%
    assert mrrc(f) == -3
