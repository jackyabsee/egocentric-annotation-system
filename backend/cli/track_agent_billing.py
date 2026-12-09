"""Compute Gemini API usage bills from real Antigravity swarm agent transcript token telemetry."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BACKEND_ROOT.parents[1]
DEFAULT_BRAIN_ROOT = Path(r"C:\Users\jacky\.gemini\antigravity\brain")
DEFAULT_DB_PATH = BACKEND_ROOT.parent / "data" / "annotations.sqlite3"
DEFAULT_EXPORTS_DIR = BACKEND_ROOT.parent / "data" / "exports"

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.service.providers import resolveModelPricingPerMillionTokens

# Official Gemini API context-caching read rate (25% of fresh input token rate -> 75% discount)
CACHE_READ_RATE_MULTIPLIER = 0.25
DEFAULT_T22_START_UTC = "2026-11-27T04:00:00Z"

# Exact T1-T22 multi-model swarm roster (12 model-pinned annotation workers + 30 spawned T* helpers + 4 infra workers)
T22_SWARM_ROSTER: list[tuple[str, str, str, str]] = [
    # (member_name, conversation_id, group_key, role_tier)
    ("flash-1", "eb27246b-36f4-438a-bd52-c8b4e6b37c44", "gemini-3.8-flash-agent", "primary"),
    ("flash-2", "b41afaf5-80f2-4d61-9755-19475a7fe465", "gemini-3.8-flash-agent", "primary"),
    ("flash2-t8", "785fdd98-59e6-40b5-a906-91be6ff1a69a", "gemini-3.8-flash-agent", "helper"),
    ("flash2-t20", "4b679b23-39f5-4ff1-9ef4-46cda8e13bae", "gemini-3.8-flash-agent", "helper"),
    ("hydro-1", "362ac728-7244-4ca6-9668-d1e81775a8a7", "gemini-4-hydrogen-agent", "primary"),
    ("hydro-2", "532e2198-e616-4697-b567-f622782973ef", "gemini-4-hydrogen-agent", "primary"),
    ("hydro1-t10", "54da2306-f163-4e88-8053-0c013c7c2f56", "gemini-4-hydrogen-agent", "helper"),
    ("hydro2-t8", "ec564ff8-9a96-42da-9c43-26a68c7af2bd", "gemini-4-hydrogen-agent", "helper"),
    ("hydro2-t20", "97161d69-e8f4-4417-a749-d40c132c5f01", "gemini-4-hydrogen-agent", "helper"),
    ("neon-1", "ddecbe3a-7a3b-4e6f-be7b-067d85ef784a", "gemini-4-neon-agent", "primary"),
    ("neon-2", "229f74f1-e366-4847-bf9f-375d67c8f0f4", "gemini-4-neon-agent", "primary"),
    ("neon1-t5-t12", "10ae981d-2b8f-4cba-ac32-1e8af75a559c", "gemini-4-neon-agent", "helper"),
    ("neon1-t10", "8638f081-879f-432a-85e7-f0294eb42428", "gemini-4-neon-agent", "helper"),
    ("t10-mid", "0ae15cc3-80fb-4370-8bf4-adb9c54796eb", "gemini-4-neon-agent", "helper"),
    ("t10-late", "a3552160-d1cc-406c-9f2c-9f02b895ecc9", "gemini-4-neon-agent", "helper"),
    ("neon2-t8", "fbee52a1-9951-4771-8f0e-8c61bf923506", "gemini-4-neon-agent", "helper"),
    ("neon2-t18-22", "3f81eb7c-b9a9-470c-843c-47e07c21e981", "gemini-4-neon-agent", "helper"),
    ("neon2-t20", "0b649145-b8fb-4372-9650-47b715142cf1", "gemini-4-neon-agent", "helper"),
    ("cbase-1", "287211a7-2929-4a13-b231-ac4d47274fb9", "gemini-4-carbon-agent", "primary"),
    ("cbase-2", "62867eb5-37ab-4a8d-985e-2407253b6aa7", "gemini-4-carbon-agent", "primary"),
    ("cbase1-t5-t7", "a0d6779c-8ad6-4f71-8a29-55e85267d910", "gemini-4-carbon-agent", "helper"),
    ("cbase1-t9-t12", "5849b625-a310-49e1-8891-59257a143c48", "gemini-4-carbon-agent", "helper"),
    ("cbase1-t10", "1166c3d4-d6b0-4ecb-92d9-e1264f07b4b7", "gemini-4-carbon-agent", "helper"),
    ("cbase2-t8", "f59997dc-257a-4d16-af26-43074add798a", "gemini-4-carbon-agent", "helper"),
    ("cbase2-t16-t18", "29adc2f2-f7e7-488f-afab-c6329ad5990f", "gemini-4-carbon-agent", "helper"),
    ("cbase2-t19-t22", "c1d96d57-d67c-46ec-907f-37cee6bee450", "gemini-4-carbon-agent", "helper"),
    ("cbase2-t20", "78f36516-359b-480e-85f9-570953d18cc7", "gemini-4-carbon-agent", "helper"),
    ("ours-1", "afcc59bc-0c40-4196-8677-9841f319a6d9", "ours-carbon (3 configurations)", "primary"),
    ("ours-2", "c99e01e3-13c9-41c8-b079-c946b5446848", "ours-carbon (3 configurations)", "primary"),
    ("ours1-t-1", "0a44717f-379d-4139-a63d-719ad00e9fc5", "ours-carbon (3 configurations)", "helper"),
    ("ours1-t-2", "8e0cbb4e-37ea-4f67-96df-3bfb573740e2", "ours-carbon (3 configurations)", "helper"),
    ("ours1-t-3", "25f7d12b-eb86-455a-9508-5300b4c865df", "ours-carbon (3 configurations)", "helper"),
    ("ours1-t-4", "34fe872d-3079-4870-a89e-f3916959fe44", "ours-carbon (3 configurations)", "helper"),
    ("ours2-t8", "143afc5e-1a7e-4696-a2fd-bda6eea28476", "ours-carbon (3 configurations)", "helper"),
    ("ours2-t16-18", "bf2ad7e8-b95a-4031-8bfe-15d5cbf323aa", "ours-carbon (3 configurations)", "helper"),
    ("ours2-t19-22", "511997b6-f3fb-4f13-9a20-4afb895b014a", "ours-carbon (3 configurations)", "helper"),
    ("ours2-t20", "b88c3b2c-971a-43f3-a43e-b021f4d3dd6c", "ours-carbon (3 configurations)", "helper"),
    ("gt-1", "4181c540-965f-4136-9ec8-d85d388b9a32", "ground-truth-visual (GT)", "primary"),
    ("gt-2", "28e0a48d-12f5-4c72-b1b1-5d64f8c996ac", "ground-truth-visual (GT)", "primary"),
    ("gt1-t3", "11c0ed1f-068c-4156-9fd5-c88411d09eb9", "ground-truth-visual (GT)", "helper"),
    ("gt1-t5-t7", "0012a9e2-54db-4101-a0b7-cddedf76d736", "ground-truth-visual (GT)", "helper"),
    ("gt1-t9-t12", "b1dff39a-931a-40c5-8125-fc990b18fe85", "ground-truth-visual (GT)", "helper"),
    ("gt1-t10", "f968a55d-1a8a-4b64-b0f9-78fe08c050c0", "ground-truth-visual (GT)", "helper"),
    ("gt2-t8", "1e3c14ef-0de0-44d8-80c2-ce3aa0c1cf32", "ground-truth-visual (GT)", "helper"),
    ("gt2-t20", "324a567e-39ee-4548-befc-8fb90424ed0b", "ground-truth-visual (GT)", "helper"),
    ("gt2-t18-22", "b486da6e-fff3-4390-954e-caf3333367e8", "ground-truth-visual (GT)", "helper"),
    ("ingestor", "6b3e7690-c366-4aaf-a4a0-aa9f6003aa44", "swarm-infra (ingestor/verifier/analyst/monitor)", "infra"),
    ("verifier", "546fce24-e097-4acf-9607-eab35f28e1ce", "swarm-infra (ingestor/verifier/analyst/monitor)", "infra"),
    ("analyst", "60c503c5-5509-4466-a120-6bc54582e702", "swarm-infra (ingestor/verifier/analyst/monitor)", "infra"),
    ("monitor", "3f5ed9af-dc2a-45b6-8d92-2cf6238e5274", "swarm-infra (ingestor/verifier/analyst/monitor)", "infra"),
]


@dataclass
class WorkerUsage:
    member_name: str
    conversation_id: str
    group_key: str
    role_tier: str
    models: list[str]
    turns: int
    fresh_input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    images_read: int
    cached_bill_usd: float
    uncached_bill_usd: float


def resolve_full_cid_map(brain_root: Path) -> dict[str, str]:
    """Verify full UUID folder names by 8-char prefix so truncated prefix typos cannot silently miss."""
    by_prefix: dict[str, str] = {}
    for p in brain_root.iterdir():
        if p.is_dir():
            by_prefix[p.name[:8]] = p.name
    return by_prefix


def compute_worker_usage(
    member_name: str,
    cid: str,
    group_key: str,
    role_tier: str,
    brain_root: Path,
    since_utc: str,
) -> WorkerUsage:
    tf = brain_root / cid / ".system_generated" / "logs" / "transcript.jsonl"
    if not tf.is_file():
        raise FileNotFoundError(f"Transcript missing for {member_name} ({cid}): {tf}")

    turns = 0
    fresh_in = 0
    cache_read = 0
    out_tok = 0
    images_read = 0
    models: set[str] = set()
    cached_bill = 0.0
    uncached_bill = 0.0

    with tf.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ts = str(rec.get("created_at") or "")
            if ts and ts < since_utc:
                continue

            for tc in rec.get("tool_calls") or []:
                if tc.get("name") == "read_file":
                    tc_str = json.dumps(tc).lower()
                    if any(ext in tc_str for ext in (".jpg", ".jpeg", ".png", ".webp")):
                        images_read += 1
            for med in rec.get("media") or []:
                m_str = json.dumps(med).lower()
                if any(ext in m_str for ext in (".jpg", ".jpeg", ".png", ".webp")):
                    images_read += 1

            in_t = int(rec.get("input_tokens") or 0)
            c_t = int(rec.get("cache_read_tokens") or 0)
            o_t = int(rec.get("output_tokens") or 0)
            if in_t == 0 and c_t == 0 and o_t == 0:
                continue

            model_raw = str(rec.get("model") or "gemini-4-carbon-high")
            model_base = model_raw.removesuffix("-high").removesuffix("-medium").removesuffix("-xhigh")
            in_rate, out_rate = resolveModelPricingPerMillionTokens(model_base)
            turns += 1
            fresh_in += in_t
            cache_read += c_t
            out_tok += o_t
            models.add(model_raw)

            cached_bill += (
                (in_t / 1_000_000.0) * in_rate
                + (c_t / 1_000_000.0) * (in_rate * CACHE_READ_RATE_MULTIPLIER)
                + (o_t / 1_000_000.0) * out_rate
            )
            uncached_bill += ((in_t + c_t) / 1_000_000.0) * in_rate + (o_t / 1_000_000.0) * out_rate

    return WorkerUsage(
        member_name=member_name,
        conversation_id=cid,
        group_key=group_key,
        role_tier=role_tier,
        models=sorted(models),
        turns=turns,
        fresh_input_tokens=fresh_in,
        cache_read_tokens=cache_read,
        output_tokens=out_tok,
        images_read=images_read,
        cached_bill_usd=round(cached_bill, 4),
        uncached_bill_usd=round(uncached_bill, 4),
    )


def query_stateless_t22_formula_costs(db_path: Path) -> tuple[float, dict[str, dict[str, float]]]:
    """Query CyberCap T1-T22 total video hours and stored per-run stateless VLM formula estimates."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    t22_dur_s = sum(
        float(r[0])
        for r in cur.execute("SELECT duration_s FROM clips WHERE clip_id LIKE 'T%'").fetchall()
    )
    by_run: dict[str, dict[str, float]] = defaultdict(
        lambda: {"clips": 0.0, "prompt_tok": 0.0, "comp_tok": 0.0, "imgs": 0.0, "usd": 0.0}
    )
    for rname, payload_json in cur.execute(
        "SELECT run_name, payload_json FROM annotation_runs WHERE clip_id LIKE 'T%'"
    ).fetchall():
        p = json.loads(payload_json)
        t = p.get("telemetry") or {}
        d = by_run[rname]
        d["clips"] += 1
        d["prompt_tok"] += float(t.get("prompt_tokens") or 0)
        d["comp_tok"] += float(t.get("completion_tokens") or 0)
        d["imgs"] += float(t.get("image_input_count") or 0)
        d["usd"] += float(t.get("estimated_cost_usd") or t.get("estimated_usd_cost") or 0.0)
    conn.close()
    return t22_dur_s / 3600.0, by_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute Gemini API bills from real agent transcript tokens.")
    parser.add_argument("--brain-root", type=Path, default=DEFAULT_BRAIN_ROOT)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_EXPORTS_DIR)
    parser.add_argument("--since-utc", type=str, default=DEFAULT_T22_START_UTC)
    args = parser.parse_args(argv)

    prefix_map = resolve_full_cid_map(args.brain_root)
    workers: list[WorkerUsage] = []
    for name, cid, grp, tier in T22_SWARM_ROSTER:
        resolved_cid = cid if (args.brain_root / cid).is_dir() else prefix_map[cid[:8]]
        workers.append(compute_worker_usage(name, resolved_cid, grp, tier, args.brain_root, args.since_utc))

    t22_hours, stateless_by_run = query_stateless_t22_formula_costs(args.db_path)

    # Group by annotation pipeline / worker group
    group_order = [
        "gemini-3.8-flash-agent",
        "gemini-4-hydrogen-agent",
        "gemini-4-neon-agent",
        "gemini-4-carbon-agent",
        "ours-carbon (3 configurations)",
        "ground-truth-visual (GT)",
        "swarm-infra (ingestor/verifier/analyst/monitor)",
    ]
    grouped: dict[str, dict[str, object]] = {}
    for g in group_order:
        items = [w for w in workers if w.group_key == g]
        fresh = sum(w.fresh_input_tokens for w in items)
        cache = sum(w.cache_read_tokens for w in items)
        out_t = sum(w.output_tokens for w in items)
        turns = sum(w.turns for w in items)
        imgs = sum(w.images_read for w in items)
        cached_usd = sum(w.cached_bill_usd for w in items)
        uncached_usd = sum(w.uncached_bill_usd for w in items)
        clip_runs_produced = 66 if g == "ours-carbon (3 configurations)" else (88 if g == "swarm-infra (ingestor/verifier/analyst/monitor)" else 22)
        video_hours_covered = t22_hours * (3.0 if g == "ours-carbon (3 configurations)" else 1.0)
        grouped[g] = {
            "worker_count": len(items),
            "primary_count": sum(1 for w in items if w.role_tier == "primary"),
            "helper_count": sum(1 for w in items if w.role_tier == "helper"),
            "turns": turns,
            "fresh_input_tokens": fresh,
            "cache_read_tokens": cache,
            "total_input_tokens": fresh + cache,
            "output_and_thought_tokens": out_t,
            "images_read": imgs,
            "cached_bill_usd": round(cached_usd, 4),
            "uncached_bill_usd": round(uncached_usd, 4),
            "usd_per_run": round(cached_usd / clip_runs_produced, 4),
            "usd_per_video_hour": round(cached_usd / video_hours_covered, 2),
        }

    annotation_groups = group_order[:6]
    ann_cached = round(sum(float(grouped[g]["cached_bill_usd"]) for g in annotation_groups), 2)
    ann_uncached = round(sum(float(grouped[g]["uncached_bill_usd"]) for g in annotation_groups), 2)
    all_cached = round(sum(float(grouped[g]["cached_bill_usd"]) for g in group_order), 2)
    all_uncached = round(sum(float(grouped[g]["uncached_bill_usd"]) for g in group_order), 2)

    out_json = {
        "since_utc": args.since_utc,
        "cybercap_t22_hours": round(t22_hours, 4),
        "cache_read_multiplier": CACHE_READ_RATE_MULTIPLIER,
        "pricing_per_1m_usd": {
            "gemini-4-neon": resolveModelPricingPerMillionTokens("gemini-4-neon"),
            "gemini-4-carbon": resolveModelPricingPerMillionTokens("gemini-4-carbon"),
            "gemini-4-hydrogen": resolveModelPricingPerMillionTokens("gemini-4-hydrogen"),
            "gemini-3.8-flash": resolveModelPricingPerMillionTokens("gemini-3.8-flash"),
        },
        "summary_totals": {
            "annotation_workers_cached_usd": ann_cached,
            "annotation_workers_uncached_usd": ann_uncached,
            "full_swarm_including_infra_cached_usd": all_cached,
            "full_swarm_including_infra_uncached_usd": all_uncached,
        },
        "groups": grouped,
        "workers": [w.__dict__ for w in workers],
        "stateless_t22_formula_totals": stateless_by_run,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "agent_usage_api_billing_report.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    md = [
        "# Real Agent-Usage Gemini API Billing Report (CyberCap `T1`–`T22` Multi-Model Swarm)",
        "",
        f"Tracked directly from `{len(workers)}` Antigravity swarm worker and spawned helper transcripts since `{args.since_utc}` covering `{t22_hours:.2f}` hours (`22` clips × `9` runs/clip = `198` runs).",
        "",
        "## 1. How Gemini API Calculates Your Bill",
        "",
        "1. **Billable Units = Exact Input Tokens + Output Tokens (Including Thinking Tokens):** Every API request counts text tokens, image tiles (`258` tokens per image `<=384px` or per `768x768` tile), and tool payloads in `input_tokens`; model answers **plus internal reasoning (`thought`) tokens** bill at the `output_tokens` rate.",
        "2. **Context Caching Discount (`0.25×` Input Rate):** In multi-turn agent loops, conversation history, system prompts, and previously read Contact Sheets are re-sent each turn as `cache_read_tokens` and billed at **25%** of the standard fresh-input rate, while newly appended frames/tool responses bill at **100%** of the input rate.",
        "3. **Interactive Agent Loop vs. Stateless Single-Shot VLM Calls:** An autonomous multi-turn agent re-reads workspace context and inspects `2×6` grids across multiple tool steps (causing high `cache_read_tokens`), whereas our production stateless API runner (`GeminiVisionProvider` in `providers.py`) makes only 1 Pass-1 call + 1 Pass-2 call + `K` Pass-3 bursts without carrying an interactive conversation history.",
        "",
        "## 2. Actual Swarm Transcript Token Usage & Equivalent API Bills (`T1`–`T22`)",
        "",
        "| Agent Group | Workers (Prim+Help) | Turns | Imgs Read | Fresh Input Tok | Cached Input Tok | Output+Thought Tok | Cached API Bill (USD) | Uncached API Bill (USD) | Cached \\$/Clip-Run | Cached \\$/Video-Hr |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for g in group_order:
        d = grouped[g]
        md.append(
            f"| **{g}** | {d['worker_count']} ({d['primary_count']}+{d['helper_count']}) | {d['turns']:,} | {d['images_read']:,} | "
            f"{d['fresh_input_tokens']:,} | {d['cache_read_tokens']:,} | {d['output_and_thought_tokens']:,} | "
            f"\\${d['cached_bill_usd']:.2f} | \\${d['uncached_bill_usd']:.2f} | \\${d['usd_per_run']:.4f} | \\${d['usd_per_video_hour']:.2f} |"
        )
    md.extend([
        f"| **Subtotal (Annotation Workers Only, 198 Runs)** | **46** | **{sum(int(grouped[g]['turns']) for g in annotation_groups):,}** | **{sum(int(grouped[g]['images_read']) for g in annotation_groups):,}** | "
        f"**{sum(int(grouped[g]['fresh_input_tokens']) for g in annotation_groups):,}** | **{sum(int(grouped[g]['cache_read_tokens']) for g in annotation_groups):,}** | **{sum(int(grouped[g]['output_and_thought_tokens']) for g in annotation_groups):,}** | "
        f"**\\${ann_cached:.2f}** | **\\${ann_uncached:.2f}** | — | — |",
        f"| **Grand Total (All 50 Swarm Conversations)** | **50** | **{sum(int(grouped[g]['turns']) for g in group_order):,}** | **{sum(int(grouped[g]['images_read']) for g in group_order):,}** | "
        f"**{sum(int(grouped[g]['fresh_input_tokens']) for g in group_order):,}** | **{sum(int(grouped[g]['cache_read_tokens']) for g in group_order):,}** | **{sum(int(grouped[g]['output_and_thought_tokens']) for g in group_order):,}** | "
        f"**\\${all_cached:.2f}** | **\\${all_uncached:.2f}** | — | — |",
        "",
        "## 3. Stateless `providers.py` API Cost Formula Comparison (`T1`–`T22` Stored Telemetry)",
        "",
        "| Run Configuration (`T1`–`T22`) | Stateless Prompt Tok | Stateless Comp Tok | Stateless Total USD | Stateless \\$/Video-Hr | Agent Interactive Cached \\$/Hr |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for rname in sorted(stateless_by_run):
        st = stateless_by_run[rname]
        s_hr = st["usd"] / t22_hours if t22_hours > 0 else 0.0
        agent_ref = grouped.get(rname, grouped["ours-carbon (3 configurations)"]) if (rname in grouped or rname.startswith(("ours-", "baseline-"))) else None
        a_hr_str = f"\\${agent_ref['usd_per_video_hour']:.2f}" if agent_ref else "—"
        md.append(
            f"| `{rname}` | {int(st['prompt_tok']):,} | {int(st['comp_tok']):,} | \\${st['usd']:.4f} | \\${s_hr:.4f} | {a_hr_str} |"
        )

    md_path = args.out_dir / "agent_usage_api_billing_report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {json_path} and {md_path} | Annotation Cached Bill=${ann_cached:.2f}, Uncached=${ann_uncached:.2f} | Full Swarm Cached=${all_cached:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
