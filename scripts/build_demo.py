"""Build the data file of the static demo page (docs/demo/) from saved evaluation results.

    uv run python scripts/build_demo.py

The demo is a replay, not a live system: every plan, violation, Judge score and timing on the page comes
from `evals/results/` (Gemini 3.8 Flash, low thinking, Judge gpt-6.1-sol). No API key, no model call.
Writes docs/demo/data.json; docs/demo/index.html is hand-written and reads it.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

from trip_agents.evals import metrics as M
from trip_agents.evals.systems import RunRecord

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "evals" / "results"
OUT = ROOT / "docs" / "demo" / "data.json"
SYSTEMS = ("full", "no_revision", "baseline_catalog")
CITY_FILES = ("bj", "cd", "hz", "sh", "xa")
# picked by hand: one of each story (see the page); all from the test split
FEATURED = [
    ("s165", "回退两次后通过：另外两个系统都超预算、排进了闭馆时间"),
    ("s097", "只生成一版会排进闭馆时间，回退一次修好；一次生成超预算"),
    ("s174", "5 天“特种兵”行程，预算只比最低可行花费多 17%，回退两次后通过"),
    ("s092", "预算明显不够：系统识别为不可行，并告诉用户"),
    ("s195", "full 的失败：检索子集里没有便宜选项，误判为预算不足"),
    ("s009", "简单样本：三个系统都通过"),
]


def load(run: str, name: str = "records.jsonl") -> list[RunRecord]:
    lines = (RES / run / name).read_text(encoding="utf-8").splitlines()
    return [RunRecord.model_validate_json(x) for x in lines if x.strip()]


def r2(x: float | None, n: int = 2) -> float | None:
    return None if x is None else round(x, n)


def catalog() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for c in CITY_FILES:
        d = json.loads((ROOT / "data" / "mock" / f"{c}.json").read_text(encoding="utf-8"))
        for h in d["hotels"]:
            out[h["id"]] = {"n": h["name"], "k": "hotel", "lat": h["lat"], "lon": h["lon"], "p": h["price_per_night"], "t": h["tier"]}
        for r in d["restaurants"]:
            out[r["id"]] = {
                "n": r["name"],
                "k": "meal",
                "lat": r["lat"],
                "lon": r["lon"],
                "p": r["avg_price_per_person"],
                "t": r["cuisine"],
            }
        for a in d["attractions"]:
            out[a["id"]] = {
                "n": a["name"], "k": "attraction", "lat": a["lat"], "lon": a["lon"], "p": a["ticket_price"],
                "o": a["open_time"], "c": a["close_time"], "t": a["category"],
            }  # fmt: skip
    return out


def closed_details(it: dict[str, Any] | None, cat: dict[str, dict[str, Any]]) -> list[str]:
    """Which attractions sit outside their opening hours (the rule behind a `closed` violation)."""
    out = []
    for d in (it or {}).get("days", []):
        for a in d["activities"]:
            x = cat.get(a.get("ref_id") or "")
            if a["kind"] != "attraction" or not x or "o" not in x:
                continue
            s, e = a["start_time"][:5], a["end_time"][:5]
            if s < x["o"] or e > x["c"]:
                out.append(f"{d['date']} {a['title']} {s}–{e}，开放时间 {x['o']}–{x['c']}")
    return out


def compact_plan(it: dict[str, Any] | None) -> dict[str, Any] | None:
    if not it:
        return None
    days = [
        {
            "date": d["date"],
            "theme": d.get("theme", ""),
            "acts": [
                [
                    a["start_time"][:5],
                    a["end_time"][:5],
                    a["kind"],
                    a["title"],
                    a.get("ref_id"),
                    a.get("est_cost", 0),
                    (a.get("notes") or "")[:60],
                ]
                for a in d["activities"]
            ],
        }
        for d in it.get("days", [])
    ]
    return {"hotel": it.get("hotel_id"), "days": days}


def run_view(r: RunRecord, cat: dict[str, dict[str, Any]]) -> dict[str, Any]:
    j = r.judge or {}
    return {
        "pass": r.hard_pass,
        "viol": r.violations,
        "closed": closed_details(r.itinerary, cat) if "closed" in r.violations else [],
        "infeasible": r.flagged_infeasible,
        "total": r2(r.plan_total_catalog, 0),
        "rev": r.revisions,
        "judge": {k: j.get(k) for k in ("richness", "preference_fit", "reasonableness")} if j else None,
        "jt": r2(r.judge_total, 1),
        "why": j.get("rationale") if j else None,
        "tools": r.tool_calls,
        "steps": r.research_steps,
        "calls": r.llm_calls,
        "tok": r.input_tokens + r.output_tokens,
        "cost": r2(r.cost_usd, 4),
        "sec": r2(r.wall_ms / 1000, 1),
        "nodes": {k: r2(v / 1000, 1) for k, v in r.node_ms.items() if v >= 50},
        "plan": compact_plan(r.itinerary),
    }


def pct(x: float | None) -> float | None:
    return None if x is None else round(100 * x, 1)


def summary(test: list[RunRecord]) -> dict[str, Any]:
    by = {s: [r for r in test if r.system == s] for s in SYSTEMS}
    out: dict[str, Any] = {"systems": {}}
    for s, rs in by.items():
        m = M.summarize(rs)
        feas = [r for r in rs if r.feasible_gold]
        diff = {d: [r for r in feas if r.difficulty == d] for d in ("easy", "medium", "hard")}
        out["systems"][s] = {
            "pass": pct(m["hard_pass"]["mean"]),
            "by_diff": {d: [sum(r.hard_pass for r in x), len(x)] for d, x in diff.items()},
            "halluc": pct(m["hallucination_rate"]["mean"]),
            "judge": r2(m["judge_total"]["mean"], 1),
            "judge_n": M.judged(rs),
            "cost": r2(fmean(r.cost_usd or 0 for r in rs), 3),
            "sec": r2(fmean(r.wall_ms for r in rs) / 1000, 0),
            "calls": r2(fmean(r.llm_calls for r in rs), 1),
            "viol": dict(Counter(v for r in rs for v in r.violations).most_common()),
            "fail": M.failure_attribution(rs) if s != "baseline_catalog" else None,
        }
    pairs = [("full", "no_revision"), ("full", "baseline_catalog"), ("no_revision", "baseline_catalog")]
    out["flips"] = [[a, b, *M.pass_flips(by[a], by[b])] for a, b in pairs]
    pj = M.paired_judge_diffs(by["full"], by["baseline_catalog"])
    pj2 = M.paired_judge_diffs(by["full"], by["no_revision"])
    out["judge_pair"] = {
        "full_vs_base": {
            "n": pj["n"], "d": r2(pj["delta"]), "ci": [r2(x) for x in pj["ci"]], "sub": {k: r2(v) for k, v in pj["sub"].items()},
        },
        "full_vs_norev": {"n": pj2["n"], "d": r2(pj2["delta"]), "ci": [r2(x) for x in pj2["ci"]]},
    }  # fmt: skip
    att = M.passing_attractions(by["full"], by["baseline_catalog"])
    out["attractions"] = {k: r2(v) for k, v in att.items()}
    full = by["full"]
    feas = [r for r in full if r.feasible_gold]
    out["agents"] = {
        "extraction": [sum(all(v for v in r.extraction.values() if v is not None) for r in full), len(full)],
        "tool_precision": r2(M.summarize(full)["tool_precision"]["mean"], 3),
        "tool_recall": r2(M.summarize(full)["tool_recall"]["mean"], 3),
        "tool_calls": sum(r.tool_calls for r in full),
        "invalid": sum(r.invalid_tool_calls for r in full),
        "dup": sum(r.duplicate_tool_calls for r in full),
        "steps": r2(fmean(r.research_steps for r in full), 1),
        "latency": {
            k: {"mean": r2(v["mean"] / 1000, 1), "p95": r2(v["p95"] / 1000, 1)}
            for k, v in M.node_latency(full).items() if (v["mean"] or 0) >= 50
        },
        "revisions": dict(sorted(Counter(r.revisions for r in full).items())),
        "rev_pass": {
            k: [sum(r.hard_pass for r in feas if r.revisions == k), sum(r.revisions == k for r in feas)]
            for k in sorted({r.revisions for r in full})
        },
        "first_pass": [sum(r.hard_pass for r in by["no_revision"] if r.feasible_gold), sum(r.feasible_gold for r in by["no_revision"])],
    }  # fmt: skip
    return out


def extras(test: list[RunRecord]) -> dict[str, Any]:
    st = load("gemini_test_stability")
    stab = M.stability(st)
    reps = defaultdict(list)
    for r in st:
        if r.feasible_gold:
            reps[r.rep].append(r.hard_pass)
    mem: dict[str, Any] = {}
    for run in ("gemini_memory_v1", "gemini_memory_v2_add_restriction", "gemini_memory_v2_inherit_override"):
        for line in (RES / run / "rows.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("error") or not row["memory"]:
                continue
            v = "v1" if run.endswith("v1") else "v2"
            mem.setdefault(row["kind"], {}).setdefault(v, []).append(row["all_fields"])
    memory = {k: {v: [sum(x), len(x)] for v, x in d.items()} for k, d in mem.items()}
    ch = [r for r in load("gemini_challenge_v1") if r.system == "full"]
    ids = {r.sample_id for r in ch}
    tmpl = [r for r in test if r.system == "full" and r.sample_id in ids]

    def rate(rs: list[RunRecord]) -> list[int]:
        f = [r for r in rs if r.feasible_gold]
        return [sum(r.hard_pass for r in f), len(f)]

    def ext(rs: list[RunRecord]) -> list[int]:
        return [sum(all(v for v in r.extraction.values() if v is not None) for r in rs), len(rs)]

    return {
        "stability": {
            "agreement": pct(stab["outcome_agreement"]), "jaccard": r2(stab["plan_jaccard"]), "judge_std": r2(stab["judge_std"]),
            "n": int(stab["n_groups"] or 0), "rep_pass": [pct(fmean(v)) for _, v in sorted(reps.items())],
        },
        "memory": memory,
        "challenge": {"template": {"pass": rate(tmpl), "ext": ext(tmpl)}, "rewritten": {"pass": rate(ch), "ext": ext(ch)}},
    }  # fmt: skip


def main() -> None:
    test = load("gemini_test_v1")
    cat = catalog()
    samples = {
        json.loads(x)["id"]: json.loads(x)
        for x in (ROOT / "evals/datasets/test.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    }
    runs: dict[str, dict[str, Any]] = defaultdict(dict)
    for r in test:
        runs[r.sample_id][r.system] = run_view(r, cat)
    used = {
        x
        for sv in runs.values()
        for v in sv.values()
        if v["plan"]
        for x in [v["plan"]["hotel"], *(a[4] for d in v["plan"]["days"] for a in d["acts"])]
        if x
    }
    out = {
        "meta": json.loads((RES / "gemini_test_v1" / "meta.json").read_text(encoding="utf-8")),
        "featured": [{"id": i, "story": s} for i, s in FEATURED],
        "samples": [
            {
                "id": sid, "difficulty": s["difficulty"], "feasible": s["feasible"], "text": s["request_text"],
                "gold": s["gold"], "min_cost": s["min_feasible_cost"], "runs": runs[sid],
            }
            for sid, s in sorted(samples.items()) if sid in runs
        ],
        "catalog": {k: v for k, v in cat.items() if k in used},
        "summary": summary(test),
        "extras": extras(test),
    }  # fmt: skip
    keep = {"model", "provider", "judge_model", "judge_provider", "split", "thinking_level", "git_commit", "n_samples", "repeats"}
    out["meta"] = {k: v for k, v in out["meta"].items() if k in keep}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB, {len(out['samples'])} samples, {len(out['catalog'])} places)"
    )


if __name__ == "__main__":
    main()
