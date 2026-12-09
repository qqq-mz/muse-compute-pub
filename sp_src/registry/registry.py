#!/usr/bin/env python3
"""Experiment registry for the stock-predict system (stdlib only).

Storage: experiments.jsonl next to this file, one JSON object per line.
An entry is keyed by exp_id; add() upserts (replaces the line with the
same exp_id), so the gate in train_wf11.py can flip E11 planned->running
->done without duplicating rows.

Required fields: exp_id, date, script, dataset, features, label, horizon,
params, status (valid|void|running|done|planned), metrics, note.
metrics should carry headline numbers: rel (XS win rate), abs (absolute
win rate), coverage, n -- an entry missing rel/abs/coverage is flagged
INCOMPLETE on add/list, per the project rule that a win rate without its
coverage is not a complete report.

Usage:
  registry.py list [--status void]
  registry.py show E6R
  registry.py add '<json>'            # or: add --file entry.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "experiments.jsonl")
STATUSES = {"valid", "void", "running", "done", "planned"}
REQUIRED = ["exp_id", "date", "script", "dataset", "features", "label",
            "horizon", "params", "status", "metrics", "note"]


def load_all():
    if not os.path.exists(STORE):
        return []
    out = []
    for line in open(STORE):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def save_all(rows):
    tmp = STORE + ".tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, STORE)


def completeness(entry):
    m = entry.get("metrics") or {}
    missing = [k for k in ("rel", "abs", "coverage") if m.get(k) is None]
    return missing


def validate(entry):
    errs = [f"missing field: {k}" for k in REQUIRED if k not in entry]
    if entry.get("status") not in STATUSES:
        errs.append(f"bad status: {entry.get('status')!r} (want one of {sorted(STATUSES)})")
    return errs


def add_entry(entry):
    errs = validate(entry)
    if errs:
        raise ValueError("; ".join(errs))
    rows = load_all()
    rows = [r for r in rows if r["exp_id"] != entry["exp_id"]]
    rows.append(entry)
    rows.sort(key=lambda r: (r["date"], r["exp_id"]))
    save_all(rows)
    miss = completeness(entry)
    warn = f" WARNING incomplete headline metrics (missing: {', '.join(miss)})" if miss else ""
    return f"registered {entry['exp_id']} status={entry['status']}.{warn}"


def cmd_list(args):
    rows = load_all()
    if args.status:
        rows = [r for r in rows if r["status"] == args.status]
    for r in rows:
        m = r.get("metrics") or {}
        miss = completeness(r)
        flag = " INCOMPLETE(no " + ",".join(miss) + ")" if miss else ""
        print(f"{r['exp_id']:<6} {r['date']}  {r['status']:<8} H={r['horizon']} "
              f"rel={m.get('rel')} abs={m.get('abs')} cov={m.get('coverage')} "
              f"n={m.get('n')}{flag}  {r['note'][:60]}")
    print(f"-- {len(rows)} entries")
    return 0


def cmd_show(args):
    for r in load_all():
        if r["exp_id"] == args.exp_id:
            print(json.dumps(r, ensure_ascii=False, indent=2))
            return 0
    print(f"no such exp_id: {args.exp_id}", file=sys.stderr)
    return 1


def cmd_add(args):
    raw = open(args.file).read() if args.file else args.json
    entry = json.loads(raw)
    print(add_entry(entry))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list"); p.add_argument("--status"); p.set_defaults(fn=cmd_list)
    p = sub.add_parser("show"); p.add_argument("exp_id"); p.set_defaults(fn=cmd_show)
    p = sub.add_parser("add"); p.add_argument("json", nargs="?"); p.add_argument("--file")
    p.set_defaults(fn=cmd_add)
    a = ap.parse_args()
    sys.exit(a.fn(a))
