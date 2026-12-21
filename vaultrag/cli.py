"""Command line entry point: one command per stage, in the order they must run.

    vaultrag fetch        download PubMedQA and the PubMed distractors
    vaultrag corpus       chunk them and build the golden set
    vaultrag index        embed into ChromaDB (resumable, the only slow stage)
    vaultrag reproduce    run every experiment against that index
    vaultrag serve        expose POST /search for Yankee AI

`vaultrag reproduce` is the one command a stranger needs.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict

from . import config as C
from . import experiments as E


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vaultrag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="bge_small", help="bge_small | bge_base | multilingual")
    p.add_argument("--strategy", default=C.DEFAULT_STRATEGY, help="chunking strategy")
    p.add_argument("--variant", default=None, help="corpus directory name (defaults to the strategy)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("fetch", help="download the public corpus")
    s.add_argument("--n", type=int, default=2500)
    s.add_argument("--distractors", type=int, default=C.DEFAULT_DISTRACTORS)
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("corpus", help="chunk and build the golden set")
    s.add_argument("--size", type=int, default=C.DEFAULT_CHUNK_WORDS)
    s.add_argument("--distractors", type=int, default=C.DEFAULT_DISTRACTORS)
    s.add_argument("--questions", type=int, default=0, help="0 = all; >0 builds a declared subset")
    s.add_argument("--force", action="store_true",
                   help="overwrite an existing corpus built from a different question count")

    s = sub.add_parser("index", help="embed into ChromaDB (resumable)")
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--max-seconds", type=float, default=1e9)

    sub.add_parser("vectors", help="cache the base embeddings as npz")

    s = sub.add_parser("eval", help="retrieval metrics against the golden set")
    s.add_argument("--k", type=int, default=10)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--ef-search", type=int, default=None)
    s.add_argument("--out", default=None, help="default: results/baseline.json, or results/baseline_<variant>.json for a variant")

    s = sub.add_parser("frontier", help="retrieval quality per protection config")
    s.add_argument("--queries", type=int, default=300)
    s.add_argument("--key", default=C.DEFAULT_KEY)
    s.add_argument("--out", default=str(C.RESULTS / "frontier.json"))

    s = sub.add_parser("attacks", help="run the inversion attacks")
    s.add_argument("--key", default=C.DEFAULT_KEY)
    s.add_argument("--pool", type=int, default=1200)
    s.add_argument("--targets", type=int, default=300)
    s.add_argument("--families", default="linear,dictionary,greedy")
    s.add_argument("--out", default=str(C.RESULTS / "attacks.json"))

    s = sub.add_parser("sweep", help="HNSW parameter sweep against exact search")
    s.add_argument("--queries", type=int, default=100)
    s.add_argument("--out", default=str(C.RESULTS / "hnsw_sweep.json"))

    s = sub.add_parser("chunking", help="compare chunking strategies on a declared subset")
    s.add_argument("--questions", type=int, default=120)
    s.add_argument("--distractor-docs", type=int, default=40)
    s.add_argument("--out", default=str(C.RESULTS / "chunking.json"))

    s = sub.add_parser("audit", help="network egress audit with a positive control")
    s.add_argument("--out", default=str(C.RESULTS / "egress_audit.json"))
    s.add_argument("--skip-control", action="store_true")

    s = sub.add_parser("export", help="write the raw Chroma archive for Yankee AI")

    s = sub.add_parser("reproduce", help="run every experiment")
    s.add_argument("--stages", default="baseline,frontier,attacks,sweep,audit")
    s.add_argument("--queries", type=int, default=300)

    s = sub.add_parser("serve", help="run the POST /search service for Yankee AI")
    s.add_argument("--db", default=None)
    s.add_argument("--key", default="")
    s.add_argument("--rotate", action="store_true")
    s.add_argument("--token", default="")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="127.0.0.1")

    s = sub.add_parser("mcp", help="run the MCP connector on stdio")
    s.add_argument("--db", default=None)
    s.add_argument("--key", default="")
    s.add_argument("--rotate", action="store_true")

    return p


def main(argv=None) -> int:
    try:
        return _dispatch(argv)
    except (ValueError, FileNotFoundError) as e:
        print(f"vaultrag: {e}", file=sys.stderr)
        return 2


def _dispatch(argv=None) -> int:
    args = build_parser().parse_args(argv)
    model, strategy = args.model, (args.variant or args.strategy)

    if args.cmd == "fetch":
        _print(E.fetch_data(args.n, args.distractors, args.force))
    elif args.cmd == "corpus":
        _print(E.prepare_corpus(args.strategy, args.size, args.distractors, args.questions, args.variant, args.force))
    elif args.cmd == "index":
        _print(E.build_index(model, strategy, args.batch, args.max_seconds))
    elif args.cmd == "vectors":
        _print(E.export_vectors(model, strategy))
    elif args.cmd == "eval":
        # a variant's metrics never overwrite the canonical full-corpus baseline
        name = "baseline.json" if not args.variant else f"baseline_{args.variant}.json"
        out = args.out or str(C.RESULTS / name)
        res = E.eval_baseline(model, strategy, args.k, args.limit, args.ef_search, out)
        _print(res["metrics"])
        print(f"vaultrag: wrote {out}", file=sys.stderr)
    elif args.cmd == "frontier":
        _print(E.run_frontier(model, strategy, args.queries, args.key, out=args.out)["rows"])
    elif args.cmd == "attacks":
        from .attack_runner import run_attacks
        fams = tuple(x.strip() for x in args.families.split(",") if x.strip())
        res = run_attacks(model=model, strategy=strategy, key=args.key, families=fams,
                          pool=args.pool, targets=args.targets, out=args.out)
        _print({c["config"]["name"]: {k: v for k, v in c.items() if k != "config"} for c in res["configs"]})
    elif args.cmd == "sweep":
        _print(E.sweep_hnsw(model, strategy, args.queries, out=args.out)["rows"])
    elif args.cmd == "chunking":
        _print(E.compare_chunking(args.questions, args.distractor_docs, model=model, out=args.out)["rows"])
    elif args.cmd == "audit":
        _print(E.run_audit(out=args.out, skip_control=args.skip_control))
    elif args.cmd == "export":
        _print(E.export_chroma(model, strategy))
    elif args.cmd == "reproduce":
        stages = tuple(x.strip() for x in args.stages.split(",") if x.strip())
        _print(E.reproduce(stages, model, strategy, args.queries))
    elif args.cmd == "serve":
        from .server import Vault, make_handler, _search_url
        from http.server import ThreadingHTTPServer
        db = args.db or str(C.db_path(model, strategy))
        vault = Vault(db, model, args.key, args.rotate)
        srv = ThreadingHTTPServer((args.host, args.port), make_handler(vault, args.token))
        print(json.dumps({"listening": _search_url(args.host, args.port), **vault.health()}), flush=True)
        srv.serve_forever()
    elif args.cmd == "mcp":
        from .mcp_server import main as mcp_main
        sys.argv = ["vaultrag-mcp", "--db", args.db or str(C.db_path(model, strategy)),
                    "--model", model, "--key", args.key] + (["--rotate"] if args.rotate else [])
        mcp_main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
