from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adapterwall import __version__
from adapterwall.checks import Result, run_all
from adapterwall.http import HttpTarget
from adapterwall.mini import SERVERS, MiniServer


def _print(results: list[Result]) -> None:
    for r in results:
        print(f"{'PASS' if r.passed else 'FAIL'}  {r.check:<8} {r.summary}")
        if r.story:
            print("      smallest example:")
            print("\n".join("      " + line for line in r.story))


def _save(path: str | None, data: object) -> None:
    if path:
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _test(args) -> int:
    if args.server not in SERVERS:
        raise ValueError(f"unknown server; choose from {', '.join(SERVERS)}")
    target = MiniServer(**SERVERS[args.server][1])
    results = run_all(target, ["support", "legal", "sales"], args.cases, args.trials)
    _print(results)
    return 0 if all(r.passed for r in results) else 1


def _bench_one(job: tuple[str, int, int]) -> dict:
    name, cases, trials = job
    results = run_all(MiniServer(**SERVERS[name][1]), ["support", "legal", "sales"], cases, trials)
    return {"what": SERVERS[name][0], "checks": {r.check: vars(r) for r in results}}


def _bench(args) -> int:
    jobs = [(name, args.cases, args.trials) for name in SERVERS]
    with ProcessPoolExecutor(args.workers) as pool:
        out = dict(zip(SERVERS, pool.map(_bench_one, jobs), strict=True))
    for name, r in out.items():
        marks = "  ".join(
            f"{k}: {'pass' if c['passed'] else 'FAIL'}" for k, c in r["checks"].items()
        )
        print(f"{name:<20} {marks}")
    _save(args.out, out)
    return 0


def _live(args) -> int:
    adapters = {"base": args.base}
    adapters.update(dict(a.split("=", 1) if "=" in a else (a, a) for a in args.adapter))
    keys = {t: os.environ[v] for t, v in (("alice", args.key_a), ("bob", args.key_b)) if v}
    target = HttpTarget(args.url, adapters, keys, args.i_run_this_server)
    names = [a for a in adapters if a != "base"] or ["base"]
    results = run_all(target, names, args.cases, args.trials)
    _print(results)
    _save(args.out, {"base": args.base, "checks": {r.check: vars(r) for r in results}})
    return 0 if all(r.passed for r in results) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="adapterwall", description="Test the wall between tenants on a multi-LoRA server"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("test", help="test one bundled server")
    p.add_argument("server", help=", ".join(SERVERS))
    p.add_argument("--cases", type=int, default=60)
    p.add_argument("--trials", type=int, default=40)
    p.set_defaults(run=_test)
    p = sub.add_parser("bench", help="test every bundled server")
    p.add_argument("--cases", type=int, default=150)
    p.add_argument("--trials", type=int, default=80)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out")
    p.set_defaults(run=_bench)
    p = sub.add_parser("live", help="test a server you run yourself")
    p.add_argument("--url", required=True)
    p.add_argument("--base", required=True, help="name of the base model on the server")
    p.add_argument("--adapter", action="append", default=[], help="adapter model name; repeatable")
    p.add_argument("--key-a", help="environment variable with the first tenant's API key")
    p.add_argument("--key-b", help="environment variable with the second tenant's API key")
    p.add_argument("--cases", type=int, default=10)
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--i-run-this-server", action="store_true")
    p.add_argument("--out")
    p.set_defaults(run=_live)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        print(f"adapterwall: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
