from outcomes.decider import export_dataset as ex


def test_fda_url_uses_two_digit_year_folder():
    assert ex.fda_url("FDA-P170032B") == "https://www.accessdata.fda.gov/cdrh_docs/pdf17/P170032B.pdf"
    assert ex.fda_url("FDA-P100018S015B") == "https://www.accessdata.fda.gov/cdrh_docs/pdf10/P100018S015B.pdf"
    assert ex.fda_url("FDA-H160002B") == "https://www.accessdata.fda.gov/cdrh_docs/pdf16/H160002B.pdf"


def test_source_url_and_type():
    assert ex.source_type("27760832") == "pubmed"
    assert ex.source_url("27760832") == "https://pubmed.ncbi.nlm.nih.gov/27760832/"
    assert ex.source_type("FDA-P170024B") == "fda_ssed"


def test_cohort_row_drops_internal_fields_and_keeps_quote():
    r = {"pmid": "123", "arm": "coil", "modality": "coil", "n": 10, "complete_n": 7, "quote": "7 of 10 (70%)",
         "cov": {"x": 1}, "family": "coil", "weight": 2.0, "months_model": 12}
    out = ex.cohort_row(r)
    assert out["source_id"] == "123" and out["source_type"] == "pubmed" and out["quote"] == "7 of 10 (70%)"
    assert not {"cov", "family", "weight", "months_model", "pmid"} & set(out)
    assert list(out)[:2] == ["source_id", "source_type"]
