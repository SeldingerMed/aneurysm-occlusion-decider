import json
import math

import pytest

from outcomes.decider import infer
from outcomes.decider.score import margins
from outcomes.decider.state import REFERENCE_STUDY


def test_coiling_routes_to_coiling_component():
    assert infer.component("coil") == "coiling"
    assert infer.component("BAC") == "coiling"
    assert infer.component("coiling_unspecified") == "coiling"
    for m in ("WEB", "intrasaccular_other", "FD", "FD_coil", "SAC"):
        assert infer.component(m) == "other"


def test_unknown_procedure_is_refused():
    with pytest.raises(ValueError, match="unknown procedure"):
        infer.component("laser")


def test_combine_matches_pipeline_scoring(tmp_path):
    # three seeds' raw [false, true] logits for one case, written the way the training job writes them
    seeds = [{"complete|coil|12": [0.2, 1.1], "adequate|coil|12": [-0.4, 2.0]},
             {"complete|coil|12": [0.0, 0.5], "adequate|coil|12": [0.1, 1.9]},
             {"complete|coil|12": [0.3, 1.6], "adequate|coil|12": [-0.2, 2.6]}]
    T = 1.2360815280116808
    got = infer.combine(seeds, T)
    # reference: per-seed margins via the scoring code, mean margin, temperature, logistic
    ms = []
    for i, lg in enumerate(seeds):
        p = tmp_path / f"s{i}.jsonl"
        p.write_text(json.dumps({"id": "case", "logits": lg}) + "\n")
        ms.append(margins(p)["case"])
    for k in seeds[0]:
        m = sum(x[k] for x in ms) / 3
        assert got[k] == pytest.approx(1 / (1 + math.exp(-m / T)), abs=1e-12)


def test_combine_requires_same_questions_in_every_seed():
    with pytest.raises(ValueError, match="same questions"):
        infer.combine([{"a": [0, 1]}, {"b": [0, 1]}], 1.0)


def test_requests_split_by_component_and_default_to_reference_study():
    case = {"aneurysm": {"size_mm": 7.2, "neck_mm": 3.5, "location": "basilar apex", "circulation": "posterior",
                         "ruptured": False, "age": 61, "sex": "female"},
            "procedures": ["coil", "WEB", "FD"], "months": 12}
    reqs = infer.build_requests(case)
    assert set(reqs) == {"coiling", "other"}
    assert set(reqs["coiling"]["questions"]) == {"complete|coil|12", "adequate|coil|12"}
    assert set(reqs["other"]["questions"]) == {"complete|WEB|12", "adequate|WEB|12",
                                               "complete|FD|12", "adequate|FD|12"}
    assert "basilar apex" in reqs["other"]["state"]
    assert "Outcome assessment: multicentre prospective study" in reqs["coiling"]["state"]
    assert REFERENCE_STUDY["scale"] == "RR"


def test_default_procedures_and_horizon():
    reqs = infer.build_requests({"aneurysm": {"size_mm": 5}})
    keys = set(reqs["coiling"]["questions"]) | set(reqs["other"]["questions"])
    assert keys == {f"{o}|{m}|12" for o in ("complete", "adequate") for m in ("coil", "WEB", "FD")}


def test_manifest_shape(tmp_path):
    man = {"base_model": "perplexity-ai/pplx-decider-flash-v1.3", "revision": "3df8d577c17facbdc995536bfb65785f1582a1e6",
           "components": {"coiling": {"temperature": 1.2, "seeds": ["coiling/seed0"]},
                          "other": {"temperature": 1.3, "seeds": ["other/seed0"]}}}
    (tmp_path / "release.json").write_text(json.dumps(man))
    assert infer.read_manifest(tmp_path)["components"]["other"]["temperature"] == 1.3
    bad = dict(man, components={"coiling": man["components"]["coiling"]})
    (tmp_path / "release.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="components"):
        infer.read_manifest(tmp_path)
