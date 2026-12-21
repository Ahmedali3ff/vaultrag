"""The claims checker must pass on the real repo and fail on a doctored one."""
from pathlib import Path

from vaultrag.claims import check

ROOT = Path(__file__).resolve().parents[1]


def test_documents_agree_with_results():
    assert check(ROOT) == []


def test_checker_catches_a_wrong_number(tmp_path):
    import json, shutil

    (tmp_path / "results").mkdir()
    for p in (ROOT / "results").glob("*.json"):
        shutil.copy(p, tmp_path / "results" / p.name)
    (tmp_path / "writeup").mkdir()
    doc = tmp_path / "writeup/WRITEUP.md"
    doc.write_text("Recall@10 is 0.999 and that is the only number here.")
    failures = check(tmp_path)
    assert failures, "a document with a fabricated number must fail the check"
    assert any("0.999" not in num for _, num in failures)


def test_checker_catches_a_missing_document_number(tmp_path):
    import json, shutil

    (tmp_path / "results").mkdir()
    for p in (ROOT / "results").glob("*.json"):
        shutil.copy(p, tmp_path / "results" / p.name)
    (tmp_path / "writeup").mkdir()
    (tmp_path / "writeup/WRITEUP.md").write_text("no numbers at all")
    assert check(tmp_path)


def test_cross_model_table_must_match_the_runs(tmp_path):
    """A stale cross-model row must fail: the table is checked against the raw runs."""
    import shutil

    (tmp_path / "results").mkdir()
    for p in (ROOT / "results").glob("*.json"):
        shutil.copy(p, tmp_path / "results" / p.name)
    (tmp_path / "writeup").mkdir()
    doc = tmp_path / "writeup/WRITEUP.md"

    good = "| BGE Base | 768 | 0.853 | 0.983 | 0.291 | 0.042 | 0.061 |"
    doc.write_text(good)
    assert not [f for f in check(tmp_path) if "cross-model" in f[1]]

    stale = "| BGE Base | 768 | 0.853 | 0.983 | 0.260 | 0.042 | 0.061 |"
    doc.write_text(stale)
    failures = check(tmp_path)
    assert any("cross-model row BGE Base: 0.291" in num for _, num in failures)


def test_three_decimals_round_half_up():
    from vaultrag.claims import f3

    assert f3(0.2905) == "0.291"
    assert f3(0.9325) == "0.933"
    assert f3(0.0885) == "0.089"
