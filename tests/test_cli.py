import pytest

from vaultrag.cli import build_parser


@pytest.mark.parametrize("argv", [
    ["fetch"], ["corpus"], ["index"], ["vectors"], ["eval"], ["frontier"], ["attacks"],
    ["sweep"], ["chunking"], ["audit"], ["export"], ["reproduce"], ["serve"], ["mcp"],
])
def test_every_stage_parses(argv):
    args = build_parser().parse_args(argv)
    assert args.cmd == argv[0]


def test_help_exits_cleanly():
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["--help"])
    assert e.value.code == 0


def test_unknown_stage_is_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["nonsense"])


def test_variant_eval_does_not_overwrite_the_canonical_baseline(tmp_path, monkeypatch):
    """A variant run must land beside the baseline, never on top of it."""
    from vaultrag import cli as cli_mod
    from vaultrag import config as C

    monkeypatch.setattr(C, "RESULTS", tmp_path)
    written = {}

    def fake_eval(model, strategy, k, limit, ef_search, out):
        written["out"] = out
        return {"metrics": {"recall@10": 0.0}}

    monkeypatch.setattr(cli_mod.E, "eval_baseline", fake_eval)
    cli_mod.main(["--variant", "recursive_sub", "eval"])
    assert written["out"] == str(tmp_path / "baseline_recursive_sub.json")
