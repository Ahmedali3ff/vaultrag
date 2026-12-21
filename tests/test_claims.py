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
