from outcomes.decider.prior import RUPTURE, recurrence_logit, twins


def _ex(rup, cls, size, y):
    a = {"size_mm": size, "ruptured": rup, "immediate_class": cls, "location": "PComA"}
    q = {"type": "noul", "instructions": "x", "criteria": {"true": "a", "false": "b"}}
    return {"id": f"p{rup}{cls}{size}", "pmid": "1", "source": "papers", "aneurysm": a, "study": {"year": 2020},
            "request": {"state": "s", "questions": {"adequate|coil|12": q, "complete|coil|12": q}},
            "obs": {"adequate|coil|12": {"y": y, "n": 1}, "complete|coil|12": {"y": y, "n": 1}}}


def test_prior_twins_encode_published_rupture_and_residual_effects():
    exs = [_ex(False, 1, 6, 1), _ex(False, 1, 8, 1), _ex(False, 1, 7, 0), _ex(True, 3, 12, 0)]
    tw = twins(exs)
    assert len(tw) == 4 * 2 * 3 and {t["source"] for t in tw} == {"prior"}
    by = {t["id"]: t for t in tw}
    u, r = by["pFalse16|prior|u1"], by["pFalse16|prior|r1"]
    assert "ruptured" in r["request"]["state"].lower()
    assert r["targets"]["adequate|coil|12"] < u["targets"]["adequate|coil|12"]
    u3 = by["pFalse16|prior|u3"]
    assert "class 3" in u3["request"]["state"] and u3["targets"]["complete|coil|12"] < u["targets"]["complete|coil|12"]
    assert recurrence_logit({"ruptured": True, "immediate_class": 1, "size_mm": 7}) == RUPTURE
    big = by["pTrue312|prior|u1"]["targets"]["complete|coil|12"]
    assert big < u["targets"]["complete|coil|12"]


def test_pre_twins_direction_and_grid():
    from outcomes.decider import prior
    base = {"source": "papers", "pmid": "1", "study": {}, "row_index": {}}
    exs = []
    for i in range(30):
        a = {"size_mm": 8.0, "age": 60, "ruptured": False, "circulation": "anterior"}
        exs.append({**base, "id": f"fd{i}", "aneurysm": a,
                    "request": {"state": "", "questions": {"complete|FD|12": "q"}},
                    "obs": {"complete|FD|12": {"y": int(i % 3 != 0), "n": 1, "w": 1.0}}})
        exs.append({**base, "id": f"sac{i}", "aneurysm": dict(a),
                    "request": {"state": "", "questions": {"adequate|SAC|12": "q"}},
                    "obs": {"adequate|SAC|12": {"y": int(i % 5 != 0), "n": 1, "w": 1.0}}})
    tw = prior.pre_twins(exs)
    assert len(tw) == 60 * 4
    fd = {(t["aneurysm"]["age"], t["aneurysm"]["branch_involved"]): t["targets"]["complete|FD|12"]
          for t in tw if t["id"].startswith("fd0|")}
    assert fd[(75, False)] < fd[(58, False)] and fd[(58, True)] < fd[(58, False)]
    sac = {(t["aneurysm"]["ruptured"], t["aneurysm"]["circulation"]): t["targets"]["adequate|SAC|12"]
           for t in tw if t["id"].startswith("sac0|")}
    assert sac[(True, "anterior")] < sac[(False, "anterior")] and sac[(False, "posterior")] < sac[(False, "anterior")]
    assert all(t["source"] == "prior" and 0 < v < 1 for t in tw for v in t["targets"].values())
