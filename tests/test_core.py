import math

import numpy as np
import pytest

from outcomes.model import Data, Design, Model, REF
from outcomes.verify import check_row, events, number_in_text


def _sim(seed=0, S=300, tau=0.6):
    rng = np.random.default_rng(seed)
    des = Design.build()
    truth = np.zeros(len(des.names))
    ix = {n: i for i, n in enumerate(des.names)}
    truth[ix["int:coil"]] = 0.8
    truth[ix["int:FD"]] = 1.2
    truth[ix["time:FD"]] = 0.9
    truth[ix["time:coil"]] = -0.2
    truth[ix["imm:fd"]] = -2.0
    truth[ix["log_size:coiling"]] = -1.0
    truth[ix["log_size:fd"]] = -0.7
    truth[ix["ruptured"]] = -0.4
    rows, X, y, n, st = [], [], [], [], []
    for s in range(S):
        mod = ["coil", "FD"][s % 2]
        u = rng.normal(0, tau)
        size = math.exp(rng.normal(math.log(7), 0.4))
        rup = float(rng.random() < 0.3) if mod == "coil" else 0.0
        for months, imm in ((0, True), (6, False), (18, False)):
            cov = dict(REF, log_size=math.log(size), ruptured=rup)
            x = des.row(mod, months, imm, cov)
            p = 1 / (1 + math.exp(-(x @ truth + u)))
            nn = int(rng.integers(20, 200))
            X.append(x); n.append(nn); y.append(rng.binomial(nn, p)); st.append(s)
    d = Data(np.array(X), np.array(y, float), np.array(n, float), np.ones(len(y)), np.array(st),
             [str(s) for s in range(S)])
    return des, d, truth, ix


def test_gradient_matches_finite_difference():
    des, d, truth, _ = _sim(S=40)
    m = Model(des)
    th = np.concatenate([truth * 0.5, [math.log(0.5)]])
    f0, g = m.negpost(th, d)
    rng = np.random.default_rng(1)
    for j in rng.choice(len(th), 8, replace=False).tolist() + [len(th) - 1]:
        e = np.zeros_like(th); e[j] = 1e-5
        fd = (m.negpost(th + e, d)[0] - m.negpost(th - e, d)[0]) / 2e-5
        assert fd == pytest.approx(g[j], rel=1e-4, abs=1e-4)


def test_recovers_known_parameters():
    # Study-level covariates are only weakly identified (one value per study), so check the
    # average over independent replicates rather than one draw.
    est = []
    for seed in range(4):
        des, d, truth, ix = _sim(seed=seed)
        m = Model(des).fit(d)
        est.append((m.beta.copy(), m.tau))
    mean_beta = np.mean([b for b, _ in est], axis=0)
    for k in ("int:coil", "int:FD", "time:FD", "time:coil", "imm:fd", "log_size:coiling", "log_size:fd", "ruptured"):
        assert mean_beta[ix[k]] == pytest.approx(truth[ix[k]], abs=0.2), k
    assert np.mean([t for _, t in est]) == pytest.approx(0.6, abs=0.08)


def test_new_center_rate_is_shrunk_toward_half_relative_to_typical():
    des, d, truth, ix = _sim(S=60)
    m = Model(des).fit(d)
    x = des.row("FD", 12, False, dict(REF))[None, :]
    pt, pn = m.p_typical_center(x)[0], m.p_new_center(x)[0]
    assert pt > 0.5 and 0.5 < pn < pt


ABS = "Complete occlusion was achieved in 78 of 100 aneurysms (78%) at 12 months; adequate occlusion 90%."


def test_verifier_accepts_literal_row():
    row = dict(modality="FD", timepoint="followup", n=100, complete_n=78, complete_pct=78.0, months=12,
               quote="Complete occlusion was achieved in 78 of 100 aneurysms (78%)")
    assert check_row(row, ABS).ok
    assert events(row, "complete") == 78


@pytest.mark.parametrize("patch,reason", [
    (dict(complete_n=77), "complete_n_not_in_abstract"),
    (dict(quote="occlusion in 78 of 100"), "quote_not_in_abstract"),
    (dict(n=110), "n_not_in_abstract"),
    (dict(complete_pct=70.0), "complete_pct_not_in_abstract"),
    (dict(modality="laser"), "bad_modality"),
    (dict(complete_n=None, complete_pct=None), "no_outcome"),
])
def test_verifier_rejects_invented_values(patch, reason):
    row = dict(modality="FD", timepoint="followup", n=100, complete_n=78, complete_pct=78.0, months=12,
               quote="Complete occlusion was achieved in 78 of 100 aneurysms (78%)")
    row.update(patch)
    v = check_row(row, ABS)
    assert not v.ok and reason in v.reasons


def test_count_pct_mismatch_detected():
    ab = "In 50 aneurysms, 40 were occluded (60%)."
    row = dict(modality="coil", timepoint="followup", n=50, complete_n=40, complete_pct=60, months=6,
               quote="In 50 aneurysms, 40 were occluded (60%).")
    assert "complete_count_pct_mismatch" in check_row(row, ab).reasons


def test_number_boundaries():
    assert number_in_text(7, "size 7 mm")
    assert not number_in_text(7, "size 17 mm")
    assert not number_in_text(7, "size 7.5 mm")
    assert number_in_text(78.5, "rate 78.5%")


def test_adequate_accepted_when_remnant_is_literal():
    ab = "Complete occlusion in 60 of 100 (60%) and neck remnant in 25 (25%)."
    row = dict(modality="coil", timepoint="followup", n=100, complete_n=60, adequate_n=85, months=12,
               quote="Complete occlusion in 60 of 100 (60%)")
    assert check_row(row, ab).ok
    row["adequate_n"] = 90  # remnant 30 is not in the text
    assert "adequate_n_not_in_abstract" in check_row(row, ab).reasons


def test_n_implied_by_literal_count_and_percentage():
    ab = "Complete obliteration occurred in 1109 patients (68%), and 146 (9%) were grade 3."
    row = dict(modality="FD", timepoint="followup", n=1617, complete_n=1109, complete_pct=68, months=6,
               quote="Complete obliteration occurred in 1109 patients (68%)")
    assert check_row(row, ab).ok
    row["n"] = 2000  # 1109/2000 = 55%, inconsistent with the literal 68%
    assert "n_not_in_abstract" in check_row(row, ab).reasons
