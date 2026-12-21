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
