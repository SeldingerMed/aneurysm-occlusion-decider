from outcomes.decider.harvest import drop_copied_followups, drop_review_rows, is_case_table
from outcomes.decider.patient_tables import check_patient, _norm


def test_case_table_filter():
    rows = [["Case", "Age", "Size", "Raymond"], ["1", "56", "7", "1"], ["2", "61", "9", "2"], ["3", "70", "5", "3"]]
    assert is_case_table("Table 1 Patient characteristics and occlusion", rows)
    summary = [["Variable", "n (%)"], ["Complete occlusion", "51 (60.6%)"], ["Remnant", "20 (16.3%)"],
               ["Residual", "9 (5%)"]]
    assert not is_case_table("Table 2 Occlusion", summary)


def test_review_rows_and_copied_followups():
    ps = [{"evidence": "8 | Arisawa et al, 2020 [8] | 62/F | SAC | Recurrence", "outcomes": []},
          {"evidence": "1 | 56 | M | 3 | Complete | None | 72 | −", "outcomes": [
              {"months": 0, "grade": "Complete"}, {"months": 72, "grade": "Complete"}]},
          {"evidence": "2 | 58 | F | 4 | Complete | Complete | 12", "outcomes": [
              {"months": 0, "grade": "Complete"}, {"months": 12, "grade": "Complete"}]}]
    kept, n = drop_review_rows(ps)
    assert n == 1 and len(kept) == 2
    out, removed = drop_copied_followups(kept)
    assert removed == 1
    assert [len(p["outcomes"]) for p in out] == [1, 2]  # copied forward vs its own follow-up cell


def test_evidence_label_prefix_and_single_case_size():
    text = _norm("[TABLE] t\n19 | 55 | Male | 5 | 5.7 | 3 | RR 1 | 12 months\n")
    p = {"treatment": "coil", "size_mm": 5.7, "age": 55, "evidence": "Case 19 | 55 | Male | 5 | 5.7 | 3 | RR 1",
         "outcomes": [{"months": 0, "scale": "RR", "grade": "RR 1", "complete": True, "adequate": True}]}
    assert check_patient(dict(p), text)[0]
    prose = _norm("A 9 mm aneurysm of the ICA was coiled. At 6 months the aneurysm was completely occluded.")
    q = {"treatment": "coil", "size_mm": 9, "evidence": "At 6 months the aneurysm was completely occluded.",
         "outcomes": [{"months": 6, "scale": "text", "grade": "completely occluded", "complete": True,
                       "adequate": True}]}
    assert check_patient(dict(q), prose)[1] == "size_not_in_row"
    assert check_patient(dict(q), prose, single=True)[0]
