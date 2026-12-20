#!/usr/bin/env python3
"""Rules vs. local LLM vs. hybrid on the 310 hand-labelled UNH syllabi.

Scoring reuses the capstone's own comparators (vendor/nexus/test_runner.py),
so the rule-based numbers here are directly comparable with the team's.

The documents are split 50/50 into dev and test by a hash of the filename.
The hybrid's per-field routing is chosen on dev only and reported on test.

  scripts/fetch_data.sh
  python src/evaluate.py                 # extract (cached) + score
  python src/evaluate.py --limit 10      # quick check
Writes results/metrics.json (aggregate numbers only; no syllabus text).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "nexus"
CACHE = ROOT / "cache"
sys.path[:0] = [str(VENDOR), str(ROOT / "src")]

FOLDERS = [("Team_Alpha_Fall_2025_syllabus", "Team_Alpha_Fall_2025.json"),
           ("Team_Nexus_Spring_2026_syllabus", "Team_Nexus_Spring_2026.json")]
STRATEGIES = ("rules", "llm", "rules_then_llm", "llm_then_rules")


def load_runner():
    with contextlib.redirect_stdout(io.StringIO()):
        import test_runner as tr          # the capstone's harness: detectors + comparators
    return tr


def field_value(preds: dict, field: str) -> str:
    return preds.get("slos_text" if field == "SLOs" else field, "Missing")


def match(tr, field, gt, pred, record) -> bool:
    if field == "SLOs":
        return tr.has_value(gt) == tr.has_value(pred)
    special = {
        "modality": tr.compare_modality,
        "assignment_types_title": tr.compare_assignment_types_title,
        "deadline_expectations_title": tr.compare_deadline_expectations_title,
        "final_grade_scale": tr.compare_grading_scale,
        "grading_process": tr.compare_grading_process,
    }
    if field == "class_location":
        return tr.compare_class_location(gt, pred, record.get("modality", ""))
    return special.get(field, tr.loose_compare)(gt, pred)


def combine(strategy, rule_v, llm_v, has_value):
    if strategy == "rules":
        return rule_v
    if strategy == "llm":
        return llm_v
    first, second = (rule_v, llm_v) if strategy == "rules_then_llm" else (llm_v, rule_v)
    return first if has_value(first) else second


def prf(c):
    p = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else 0.0
    r = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, **c}


def split_of(fname: str) -> str:
    return "dev" if int(hashlib.sha1(fname.encode()).hexdigest(), 16) % 2 == 0 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-llm", action="store_true", help="score rules only (no model needed)")
    args = ap.parse_args()
    tr = load_runner()
    extractor = None
    CACHE.mkdir(exist_ok=True)
    docs = []
    for folder, gt_file in FOLDERS:
        records = json.load(open(VENDOR / gt_file, encoding="utf-8-sig"))
        for rec in records[: args.limit]:
            path = VENDOR / folder / rec["filename"]
            if not path.exists():
                continue
            key = hashlib.sha1(f"{folder}/{rec['filename']}".encode()).hexdigest()[:16]
            cpath = CACHE / f"{key}.json"
            cached = json.loads(cpath.read_text()) if cpath.exists() else {}
            if "text" not in cached:
                with contextlib.redirect_stdout(io.StringIO()):
                    ext = tr.extract_text_from_pdf if path.suffix.lower() == ".pdf" else tr.extract_text_from_docx
                    cached["text"] = ext(str(path)) or ""
            if "rules" not in cached:
                with contextlib.redirect_stdout(io.StringIO()):
                    cached["rules"] = tr.detect_all_fields(cached["text"])
            if "llm" not in cached and not args.no_llm:
                if extractor is None:
                    from llm_extract import LLMExtractor
                    extractor = LLMExtractor()
                e = extractor.extract(cached["text"])
                cached["llm"] = {**e.fields, "slos_text": e.fields.get("SLOs", "Missing")}
                cached["llm_blocked"], cached["llm_seconds"] = e.blocked, e.seconds
                print(f"  {len(docs)+1:3d} {e.seconds:5.1f}s blocked={len(e.blocked)}", flush=True)
            cpath.write_text(json.dumps(cached, default=str))
            docs.append((split_of(rec["filename"]), rec, cached))

    fields = list(tr.SUPPORTED_FIELDS)
    strategies = ("rules",) if args.no_llm else STRATEGIES
    counts = {s: {sp: defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0, "TN": 0}) for sp in ("dev", "test", "all")}
              for s in strategies + ("hybrid",)}

    def tally(strategy, split, field, gt, pred, rec):
        for sp in (split, "all"):
            tr.update_field_stats(counts[strategy][sp][field], gt, pred, match(tr, field, gt, pred, rec))

    for split, rec, c in docs:
        for f in fields:
            if f not in rec:
                continue
            for s in strategies:
                pred = combine(s, field_value(c["rules"], f), field_value(c.get("llm", {}), f), tr.has_value)
                tally(s, split, f, rec[f], pred, rec)

    # Hybrid: per field, the strategy with the best DEV F1 (ties -> rules, the cheaper one).
    routing = {}
    for f in fields:
        routing[f] = max(strategies, key=lambda s: (round(prf(counts[s]["dev"][f])["f1"], 4), s == "rules"))
    for split, rec, c in docs:
        for f in fields:
            if f in rec:
                pred = combine(routing[f], field_value(c["rules"], f), field_value(c.get("llm", {}), f), tr.has_value)
                tally("hybrid", split, f, rec[f], pred, rec)

    def overall(per_field):
        tot = defaultdict(int)
        for v in per_field.values():
            for k in ("TP", "FP", "FN", "TN"):
                tot[k] += v[k]
        return prf(dict(tot))

    out = {"n_docs": {sp: sum(d[0] == sp for d in docs) for sp in ("dev", "test")} | {"all": len(docs)},
           "routing": routing, "strategies": {}}
    for s, by_split in counts.items():
        if s == "hybrid" and args.no_llm:
            continue
        out["strategies"][s] = {sp: {"overall": overall(pf), "fields": {f: prf(v) for f, v in pf.items()}}
                                for sp, pf in by_split.items()}
    llm_docs = [c for _, _, c in docs if "llm" in c]
    if llm_docs:
        out["llm"] = {"median_seconds_per_doc": sorted(c["llm_seconds"] for c in llm_docs)[len(llm_docs) // 2],
                      "blocked_values": sum(len(c["llm_blocked"]) for c in llm_docs),
                      "blocked_by_field": {f: sum(f in c["llm_blocked"] for c in llm_docs) for f in fields}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"\n{'':16s}" + "".join(f"{s:>16s}" for s in out["strategies"]))
    for sp in ("dev", "test", "all"):
        print(f"{'F1 ' + sp:16s}" + "".join(f"{out['strategies'][s][sp]['overall']['f1']:16.3f}" for s in out["strategies"]))


if __name__ == "__main__":
    main()
