#!/usr/bin/env python3
"""Export allowlisted fleet telemetry and paper statistics without private text.

Only catalog metadata, numeric telemetry, and salted pseudonyms leave the input
stores. Dates and hours use UTC. API-equivalent costs are not cash expenditure.
The 365-day export and unrestricted-history outcome audit are separate cohorts.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import datetime as dt
import hmac
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time

# Importing the read-only plugin must not create __pycache__ files in it.
sys.dont_write_bytecode = True

DEFAULT_FLEET_SCRIPTS = os.environ.get(
    "AGY_FLEET_SCRIPTS",
    os.path.expanduser("~/.gemini/config/plugins/agy-fleet/scripts"),
)
CUTOVER = "2026-12-18"
OUTPUT_NAMES = ("anonymized_runs.jsonl", "anonymized_workflows.jsonl",
                "anonymized_summary.json")
USAGE_FIELDS = ("in_uncached", "cache_read", "cache_write", "in_total", "out",
                "reasoning", "coverage")
TIMING_FIELDS = ("boot_ms", "ttft_ms", "model_ms", "tool_ms", "wall_ms",
                 "timeout_mode", "base_timeout_s", "max_timeout_s",
                 "timeout_extensions", "extended_s", "execution_elapsed_s",
                 "censor_elapsed_s", "last_progress_age_s", "stop_reason")
RUN_TEXT_FIELDS = ("pool", "adapter", "agent_id", "thinking", "mode", "role",
                   "specialty", "complexity_tier", "session_mode", "billing_mode")
RUN_NUMBER_FIELDS = ("duration_s", "exit_code", "turns", "step_count",
                     "warm_cache_hit_pct", "cost_api_eq")
RUN_FIELDS = frozenset(("run_idx", "conv_hash", "workflow_hash", "workflow_stage",
                        "workflow_round", "date", "hour_utc", "rel_ts_s", "model",
                        "exit_class", "quota_hit", "usage", "timing", "outcome",
                        "outcome_source") + RUN_TEXT_FIELDS + RUN_NUMBER_FIELDS)
WORKFLOW_FIELDS = ("wf_hash", "conv_hash", "runs_n", "stages", "max_round",
                   "orchestrator", "initial_executor", "first_reviewer",
                   "complexity_mode", "closure", "accepted", "convergence_rounds",
                   "fpcr_eligible", "fpcr_success", "elapsed_s", "wall_time_s",
                   "total_cost_api_eq", "cost_complete", "utility_outcome",
                   "observed_rework", "first_r1", "has_missing_r1_verdict")
FORBIDDEN_KEYS = frozenset(("label", "note", "session_key", "session_id", "trace_rel",
                            "stream_rel", "workspace", "pid", "run_id",
                            "parent_conv_id", "workflow_id", "task_id"))
PII_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"/Users/", r"/home/", r"/private/tmp/",
    r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", r"\b192\.168\.", r"\b10\.66\.",
    r"\b100\.\d+\.\d+\.\d+", r"r_\d{9,}_[0-9a-f]+", r"wf_[0-9a-f]{32}",
))
ACTIVE_TIMEOUTS = ("timeout_generating", "timeout_working", "timeout_in_tool")
SUMMARY_NUMBERS = ("total_runs", "coding_runs_n", "review_runs_n", "reviewed_coding_n",
                   "quarantined_verdicts_n", "orchestrator_overclaim_n",
                   "reviewed_claimed_clean_n", "orchestrator_overclaim_rate",
                   "orchestrator_stricter_n", "disagreement_n", "reviewed_both_n",
                   "disagreement_rate")
OUTCOME_LABELS = ("clean", "rework", "takeover", "fail", "unrated")
BASIS_LABELS = ("review_run", "user_override", "orchestrator_stricter", "reviewed_agreed",
                "reviewer_downgraded", "reviewer_only", "workflow_failed", "auto_exit",
                "orchestrator_only", "unrated")
COVERAGE_NUMBERS = ("ledger_runs_n", "explicit_workflows_n", "in_window_workflows_n",
                    "excluded_incomplete_workflows_n", "excluded_no_reviewer_workflows_n",
                    "excluded_no_executor_workflows_n", "out_of_window_workflows_n",
                    "unlinked_runs_n", "excluded_corrupt_n", "excluded_corrupt_runs_n",
                    "excluded_corrupt_workflows_n", "orphan_workflow_events_n",
                    "inferred_candidate_traces_n", "complete_workflows_n",
                    "closed_complete_workflows_n", "unclosed_complete_workflows_n",
                    "unclosed_rate", "missing_r1_verdict_n",
                    "round_transition_without_verdict_n")
CORRUPT_REASONS = ("malformed_parent_conv_id", "malformed_workflow_id",
                   "corrupt_workflow_round", "malformed_depends_on", "corrupt_workflow_type",
                   "meta_conflict", "meta_corrupt", "workflow_id_corrupt", "cross_conversation")
FPCR_FIELDS = ("delivered_n", "eligible_n", "missing_n", "observed", "lower", "upper")
_READ_ONLY = False
_AUDIT_INSTALLED = False


class PIIError(ValueError):
    """An export contains prohibited data; diagnostics never echo that data."""


def _read_only_hook(event, args):
    if not _READ_ONLY:
        return
    if event == "open":
        _, mode, flags = args
        if ((flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
                or (mode and any(char in mode for char in "wax+"))):
            raise PermissionError("Telemetry inputs are strictly read-only")
    elif event in {"os.remove", "os.rename", "os.mkdir", "os.rmdir", "os.link",
                   "os.symlink", "os.chmod", "os.chown", "os.truncate", "os.utime"}:
        raise PermissionError("Telemetry inputs are strictly read-only")


@contextmanager
def read_only_inputs():
    """Deny writes, including the loader's optional correction-cache refresh.

    The upstream loader already tolerates a read-only correction store. Its
    in-memory repairs and pricing still run; only persistence is denied.
    """
    global _READ_ONLY, _AUDIT_INSTALLED
    if not _AUDIT_INSTALLED:
        sys.addaudithook(_read_only_hook)
        _AUDIT_INSTALLED = True
    previous, _READ_ONLY = _READ_ONLY, True
    try:
        yield
    finally:
        _READ_ONLY = previous


def load_sources(directory):
    modules = []
    for name, filename in (("_paper_budget", "agent-budget.py"),
                           ("_paper_orchestration", "fleet_orchestration.py"),
                           ("_paper_cli_history", "cli-history.py")):
        spec = importlib.util.spec_from_file_location(name, directory / filename)
        if spec is None or spec.loader is None:
            raise ImportError("Cannot import fleet telemetry sources")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return tuple(modules)


def number(value):
    try:
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None
    except OverflowError:
        return None


def text(value):
    return value if isinstance(value, str) else None


def pseudonym(value, prefix, salt):
    if not isinstance(value, str) or not value:
        return None
    digest = hmac.new(salt.encode("utf-8"), (prefix + "\0" + value).encode("utf-8"), hashlib.sha256)
    return prefix + "_" + digest.hexdigest()[:8]


def run_time(run):
    return number(run.get("started_at")) or number(run.get("ts")) or 0.0


def ordered_runs(runs):
    return sorted((r for r in runs if r.get("telemetry_only") is not True),
                  key=lambda r: (run_time(r), str(r.get("run_id") or "")))


def nested_telemetry(value, fields, text_fields):
    if not isinstance(value, dict):
        return None
    return {key: text(value.get(key)) if key in text_fields else number(value.get(key))
            for key in fields}


def export_runs(runs, outcomes, salt, orchestration):
    t0 = run_time(runs[0]) if runs else 0.0
    result = []
    for index, run in enumerate(runs, 1):
        timestamp = run_time(run)
        date = dt.datetime.fromtimestamp(timestamp, dt.timezone.utc)
        outcome = outcomes.get(run.get("run_id"), {})
        row = {
            "run_idx": "run_{:04d}".format(index),
            "conv_hash": pseudonym(run.get("parent_conv_id"), "c", salt),
            "workflow_hash": pseudonym(run.get("workflow_id"), "wf", salt),
            "workflow_stage": text(run.get("workflow_stage")),
            "workflow_round": number(run.get("workflow_round")),
            "date": date.date().isoformat(), "hour_utc": date.hour,
            "rel_ts_s": round(timestamp - t0, 2),
            "model": orchestration._executor_label(run),
            "exit_class": text(run.get("exit_class")),
            "quota_hit": run.get("quota_hit") is True,
            "usage": nested_telemetry(run.get("usage"), USAGE_FIELDS, {"coverage"}),
            "timing": nested_telemetry(run.get("timing"), TIMING_FIELDS,
                                       {"timeout_mode", "stop_reason"}),
            "outcome": text(outcome.get("label")) or "unrated",
            "outcome_source": text(outcome.get("source")) or "",
        }
        row.update((key, text(run.get(key))) for key in RUN_TEXT_FIELDS)
        row.update((key, number(run.get(key))) for key in RUN_NUMBER_FIELDS)
        result.append(row)
    return result


def export_workflows(runs, events, conversations, salt, orchestration):
    grouped, poisoned = orchestration._workflow_run_groups(runs)
    events_by_workflow = defaultdict(list)
    for event in events:
        events_by_workflow[event.get("workflow_id")].append(event)
    result = []
    for wid, members in sorted(grouped.items(), key=lambda item: (min(map(run_time, item[1])), item[0])):
        parents = {r["parent_conv_id"] for r in members if isinstance(r.get("parent_conv_id"), str) and r["parent_conv_id"]}
        parent = next(iter(parents)) if len(parents) == 1 else None
        quarantined = wid in poisoned
        replay = ({} if quarantined else
                  orchestration._replay_workflow(wid, members, events_by_workflow[wid]))
        trio = orchestration._composition_tuple(members, conversations.get(parent),
                                                replay.get("validated_verdicts", []),
                                                replay.get("first_reviewer_run_id"))
        row = dict.fromkeys(WORKFLOW_FIELDS)
        row.update(wf_hash=pseudonym(wid, "wf", salt), conv_hash=pseudonym(parent, "c", salt),
                   runs_n=len(members),
                   stages=sorted({orchestration._run_stage(r) for r in members}),
                   max_round=max(orchestration._run_round(r) for r in members),
                   orchestrator=trio[0], initial_executor=trio[1], first_reviewer=trio[2],
                   complexity_mode=orchestration._modal_complexity_tier(members))
        for key in ("closure", "accepted", "convergence_rounds", "fpcr_eligible", "fpcr_success",
                    "elapsed_s", "wall_time_s", "total_cost_api_eq", "cost_complete",
                    "utility_outcome", "observed_rework", "first_r1"):
            row[key] = replay.get(key)
        if quarantined:
            row["closure"] = "quarantined"
        row["has_missing_r1_verdict"] = replay.get("first_r1") is None
        result.append(row)
    return result


def percentile(values, quantile):
    ordered = sorted(v for v in values if number(v) is not None)
    if not ordered:
        return None
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def values(rows, key):
    return [r[key] for r in rows if number(r.get(key)) is not None]


def cost_total(rows):
    return round(math.fsum(values(rows, "cost_api_eq")), 6)


def is_ok(run):
    return run.get("exit_code") == 0 or run.get("exit_class") in ("ok", "ok_extended")


def is_timeout(run):
    return str(run.get("exit_class") or "").startswith("timeout") or run.get("exit_code") == 124


def saved_by_extension(run):
    timing = run.get("timing") or {}
    extensions = number(timing.get("timeout_extensions")) or 0
    duration, base = number(run.get("duration_s")), number(timing.get("base_timeout_s"))
    return run.get("exit_code") == 0 and (extensions > 0 or (
        timing.get("timeout_mode") == "dynamic" and duration is not None
        and base is not None and duration > base))


def daily_timeouts(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[run["date"]].append(run)
    result = []
    for date, members in sorted(grouped.items()):
        total = sum(is_timeout(r) for r in members)
        row = {"date": date, "total": len(members), "ok": sum(is_ok(r) for r in members),
               "timeout_total": total, "timeout_rate": total / len(members)}
        row.update((key, sum(r.get("exit_class") == key for r in members))
                   for key in ACTIVE_TIMEOUTS + ("timeout_stalled",))
        row["timeout_unclassified"] = total - sum(row[key] for key in ACTIVE_TIMEOUTS + ("timeout_stalled",))
        row["dynamic_mode_runs"] = sum((r.get("timing") or {}).get("timeout_mode") == "dynamic" for r in members)
        row["saved_by_extension_n"] = sum(saved_by_extension(r) for r in members)
        result.append(row)
    return result


def timeout_cutover(daily):
    def cohort(rows):
        n = sum(r["total"] for r in rows)
        timeouts = sum(r["timeout_total"] for r in rows)
        return {"n": n, "timeouts": timeouts, "rate": timeouts / n if n else None,
                "active_classified": sum(r[k] for r in rows for k in ACTIVE_TIMEOUTS),
                "stalled_classified": sum(r["timeout_stalled"] for r in rows),
                "unclassified": sum(r["timeout_unclassified"] for r in rows),
                "saved_by_extension_n": sum(r["saved_by_extension_n"] for r in rows)}
    pre = cohort([r for r in daily if r["date"] < CUTOVER])
    post = cohort([r for r in daily if r["date"] >= CUTOVER])
    z = p_value = None
    if pre["n"] and post["n"]:
        pooled = (pre["timeouts"] + post["timeouts"]) / (pre["n"] + post["n"])
        variance = pooled * (1 - pooled) * (1 / pre["n"] + 1 / post["n"])
        z = (pre["rate"] - post["rate"]) / math.sqrt(variance) if variance else 0.0
        p_value = math.erfc(abs(z) / math.sqrt(2))
    return {"cutover_date": CUTOVER, "pre": pre, "post": post,
            "reduction_factor": pre["rate"] / post["rate"] if pre["rate"] is not None and post["rate"] else None,
            "test": {"method": "two_proportion_z_two_sided", "z_stat": z, "p_value": p_value}}


def group_statistics(runs, field):
    groups = defaultdict(list)
    for run in runs:
        groups[run.get(field) or "unknown"].append(run)
    result = []
    for name, members in sorted(groups.items()):
        duration = values(members, "duration_s")
        row = {field: name, "n": len(members), "ok_n": sum(is_ok(r) for r in members),
               "med_dur_s": percentile(duration, 0.5), "api_eq_usd": cost_total(members)}
        if field == "pool":
            cache = values(members, "warm_cache_hit_pct")
            ttft = [(r.get("timing") or {}).get("ttft_ms") for r in members]
            row.update(timeout_n=sum(is_timeout(r) for r in members),
                       priced_n=len(values(members, "cost_api_eq")), cache_n=len(cache),
                       med_cache_hit_pct=percentile(cache, 0.5),
                       p25_cache_hit_pct=percentile(cache, 0.25),
                       p75_cache_hit_pct=percentile(cache, 0.75),
                       p90_dur_s=percentile(duration, 0.9), med_ttft_ms=percentile(ttft, 0.5))
            row["timeout_rate"] = row["timeout_n"] / row["n"]
        else:
            row["ok_rate"] = row["ok_n"] / row["n"]
        result.append(row)
    return result


def safe_outcome_summary(source):
    result = {key: number(source[key]) for key in SUMMARY_NUMBERS}
    for key, allowed in (("basis_counts", BASIS_LABELS), ("claimed_counts", OUTCOME_LABELS),
                         ("combined_counts", OUTCOME_LABELS)):
        result[key] = {k: number(source[key][k]) for k in allowed if k in source[key]}
    if result != source:
        raise ValueError("Upstream outcome summary no longer matches its whitelist")
    return result


def safe_coverage(source):
    result = {key: number(source[key]) for key in COVERAGE_NUMBERS}
    result["provenance"] = text(source["provenance"])
    result["corrupt_reasons"] = {key: number(source["corrupt_reasons"][key])
                                 for key in CORRUPT_REASONS if key in source["corrupt_reasons"]}
    result["fpcr_bounds"] = {key: number(source["fpcr_bounds"][key]) for key in FPCR_FIELDS}
    if result != {key: value for key, value in source.items() if key != "unlinked_runs"}:
        raise ValueError("Upstream composition coverage no longer matches its whitelist")
    return result


def overclaim_statistics(runs, all_time_runs, events, conversations, orchestration, now):
    def summary(members, ids=None):
        source = orchestration.derive_combined_outcomes(members, events, summary_run_ids=ids)["summary"]
        return safe_outcome_summary(source)
    def explicit_ids(members):
        return {r["run_id"] for r in members if orchestration._valid_workflow_id(r.get("workflow_id"))}
    recent_ids = {r["run_id"] for r in runs[-200:]}
    result = summary(runs)
    result.update(
        recent_200_summary=summary(runs, recent_ids),
        explicit_workflow_summary=summary(runs, explicit_ids(runs)),
        all_time_summary=summary(all_time_runs),
        all_time_explicit_workflow_summary=summary(all_time_runs, explicit_ids(all_time_runs)),
        scopes={"summary": "365-day delegated export cohort",
                "recent_200_summary": "latest 200 exported runs; verdict validation uses full export cohort",
                "explicit_workflow_summary": "exported runs with valid explicit workflow identifiers",
                "all_time_summary": "all delegated ledger history; no date or count limit",
                "all_time_explicit_workflow_summary": "all-time delegated runs with valid explicit workflow identifiers"})
    composition = orchestration.build_composition_leaderboard(
        conversations, runs, events, days=365, provenance="explicit_plus_inferred", now=now)
    result["composition_coverage"] = safe_coverage(composition["coverage"])
    return result


def cli_history_totals(cache):
    providers = defaultdict(lambda: {"turns": 0, "tokens": 0, "costs": []})
    for entry in cache.get("files", {}).values():
        for bucket in entry.get("buckets", []):
            provider = text(bucket.get("provider")) or "unknown"
            group = providers[provider]
            group["turns"] += number(bucket.get("turns")) or 0
            group["tokens"] += number(bucket.get("tokens")) or 0
            cost = number(bucket.get("cost"))
            if cost is not None:
                group["costs"].append(cost)
    rows = [{"provider": provider, "turns": group["turns"],
             "tokens_m": group["tokens"] / 1_000_000,
             "api_eq_usd": round(math.fsum(group["costs"]), 6)}
            for provider, group in sorted(providers.items())]
    return {"by_provider": rows,
            "grand_total": {"turns": sum(g["turns"] for g in providers.values()),
                            "tokens_m": sum(g["tokens"] for g in providers.values()) / 1_000_000,
                            "api_eq_usd": round(math.fsum(c for g in providers.values() for c in g["costs"]), 6)}}


def build_summary(runs, raw_runs, all_time_runs, events, conversations, cache, orchestration, now):
    cache_hits = values(runs, "warm_cache_hit_pct")
    daily = daily_timeouts(runs)
    return {
        "dataset": {"date_range": {"start": runs[0]["date"] if runs else None,
                                   "end": runs[-1]["date"] if runs else None},
                    "window_days": 365, "total_delegated_runs": len(runs),
                    "priced_runs_n": len(values(runs, "cost_api_eq")),
                    "total_api_eq_usd": cost_total(runs),
                    "pools_n": len({r["pool"] for r in runs if r["pool"]}),
                    "cache_telemetry_runs_n": len(cache_hits),
                    "median_warm_cache_hit_pct": percentile(cache_hits, 0.5),
                    "mean_warm_cache_hit_pct": statistics.mean(cache_hits) if cache_hits else None,
                    "p25_warm_cache_hit_pct": percentile(cache_hits, 0.25),
                    "p75_warm_cache_hit_pct": percentile(cache_hits, 0.75)},
        "daily_timeouts": daily, "timeout_cutover": timeout_cutover(daily),
        "by_pool": group_statistics(runs, "pool"), "by_role": group_statistics(runs, "role"),
        "overclaim": overclaim_statistics(raw_runs, all_time_runs, events, conversations, orchestration, now),
        "cli_history_totals": cli_history_totals(cache),
        "pii_audit": {"passed": True, "hits": 0, "files_scanned": len(OUTPUT_NAMES)},
    }


def pii_hits(value):
    hits = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in FORBIDDEN_KEYS:
                hits.append("forbidden_key")
            hits.extend(pii_hits(key))
            hits.extend(pii_hits(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            hits.extend(pii_hits(item))
    elif isinstance(value, str):
        for index, pattern in enumerate(PII_PATTERNS):
            hits.extend("pattern_{}".format(index) for _ in pattern.finditer(value))
    return hits


def audit_files(paths):
    hits = []
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            if path.suffix == ".jsonl":
                for line in stream:
                    hits.extend(pii_hits(line))
                    hits.extend(pii_hits(json.loads(line)))
            else:
                content = stream.read()
                hits.extend(pii_hits(content))
                hits.extend(pii_hits(json.loads(content)))
    if hits:
        raise PIIError("PII audit FAILED: {} prohibited matches (values withheld)".format(len(hits)))
    return {"passed": True, "hits": 0, "files_scanned": len(paths)}


def write_export(directory, runs, workflows, summary):
    # Validate before opening any output: a bad metadata value must not leak even
    # briefly. Then independently scan every completed file, including summary.
    for payload in (runs, workflows, summary):
        hits = pii_hits(payload)
        if hits:
            raise PIIError("PII audit FAILED before export: {} prohibited matches (values withheld)".format(len(hits)))
    if any(set(row) != RUN_FIELDS for row in runs):
        raise ValueError("Run export does not match the strict whitelist")
    if any(set(row) != set(WORKFLOW_FIELDS) for row in workflows):
        raise ValueError("Workflow export does not match the strict whitelist")
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / name for name in OUTPUT_NAMES]
    for path, payload in zip(paths, (runs, workflows, summary)):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            if path.suffix == ".jsonl":
                for row in payload:
                    json.dump(row, stream, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
                    stream.write("\n")
            else:
                json.dump(payload, stream, ensure_ascii=True, allow_nan=False, indent=2)
                stream.write("\n")
    audit = audit_files(paths)
    if summary["pii_audit"] != audit:
        raise ValueError("Recorded PII audit does not match the completed scan")
    return audit


def self_test(orchestration):
    checks = 0

    def check(name, condition):
        nonlocal checks
        if not condition:
            raise AssertionError("Self-test failed: " + name)
        checks += 1

    def rejects(payload):
        return bool(pii_hits(payload))

    now = dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc).timestamp()
    wid = "wf_" + "a" * 32
    rid = "r_1797600000_abcdef"
    home_user = "/".join(("", "Users", "alice"))
    linux_home = "/".join(("", "home", "alice"))
    test_email = "alice" + "@example.com"
    base = {"run_id": rid, "parent_conv_id": "private-conversation", "workflow_id": wid,
            "workflow_stage": "execute", "workflow_round": 1, "started_at": now - 100,
            "ended_at": now - 10, "ts": now - 100, "duration_s": 90, "exit_code": 0,
            "exit_class": "ok", "pool": "test-pool", "role": "project-coding",
            "model": "fallback", "model_resolved": "provider/GPT-Example (high)",
            "cost_api_eq": 1.25, "warm_cache_hit_pct": 75,
            "usage": {"in_total": 100, "cache_read": 75, "coverage": "full", "note": home_user},
            "timing": {"timeout_mode": "dynamic", "base_timeout_s": 60,
                       "timeout_extensions": 1, "note": test_email},
            "label": home_user, "note": test_email, "pid": 123,
            "session_id": "secret", "workspace": linux_home, "unexpected": "private"}
    outcomes = {rid: {"label": "clean", "source": "orchestrator", "note": home_user}}
    raw = ordered_runs([base, dict(base, telemetry_only=True, run_id="excluded")])
    exported = export_runs(raw, outcomes, "test-salt", orchestration)
    row = exported[0]
    check("telemetry-only excluded", len(raw) == 1)
    check("run whitelist exact", set(row) == RUN_FIELDS)
    check("private fields removed recursively", not pii_hits(row))
    check("usage whitelist exact", set(row["usage"]) == set(USAGE_FIELDS))
    check("timing whitelist exact", set(row["timing"]) == set(TIMING_FIELDS))
    check("outcome join strips note", (row["outcome"], row["outcome_source"]) == ("clean", "orchestrator"))
    check("normalized resolved model preferred", row["model"] == "gpt-example")
    check("sequential run pseudonym", row["run_idx"] == "run_0001")
    check("zero relative origin", row["rel_ts_s"] == 0)
    check("UTC calendar fields", (row["date"], row["hour_utc"]) == ("2026-12-20", 23))
    check("deterministic hashing", pseudonym("id", "c", "salt") == pseudonym("id", "c", "salt"))
    check("salt changes pseudonym", pseudonym("id", "c", "salt") != pseudonym("id", "c", "other"))
    check("hash domains separated", pseudonym("id", "c", "salt")[2:] != pseudonym("id", "wf", "salt")[3:])
    check("hash format", re.fullmatch(r"c_[0-9a-f]{8}", row["conv_hash"]) is not None)
    check("missing identifiers stay null", pseudonym(None, "c", "salt") is None and pseudonym("", "wf", "salt") is None)
    for injection in (home_user, linux_home, "/private/tmp/private", test_email,
                      "192.168.1.2", "10.66.1.2", "100.64.1.2", rid, wid):
        check("scanner rejects injected sensitive string", rejects({"safe": injection}))
    for key in sorted(FORBIDDEN_KEYS):
        check("scanner rejects forbidden key", rejects({key: "innocent"}))
    check("nested field cannot smuggle an object", nested_telemetry({"boot_ms": {"note": "secret"}}, TIMING_FIELDS, {"timeout_mode", "stop_reason"})["boot_ms"] is None)
    check("missing nested telemetry is null", nested_telemetry(None, USAGE_FIELDS, {"coverage"}) is None)
    check("nonfinite numeric telemetry removed", number(float("nan")) is None and number(float("inf")) is None)
    tied = ordered_runs([dict(base, run_id="z"), dict(base, run_id="a"), dict(base, run_id="early", started_at=now-101)])
    check("chronological stable identifier ordering", [r["run_id"] for r in tied] == ["early", "a", "z"])
    rounded = export_runs(ordered_runs([base, dict(base, run_id="later", started_at=now-99.876)]), outcomes, "s", orchestration)
    check("relative seconds rounded", rounded[1]["rel_ts_s"] == 0.12)
    check("extension counter saves successful run", saved_by_extension(row))
    fallback = dict(row, timing={"timeout_mode": "dynamic", "base_timeout_s": 60})
    check("dynamic elapsed fallback saves successful run", saved_by_extension(fallback))
    check("failed extended run never saved", not saved_by_extension(dict(fallback, exit_code=124)))
    check("exact timeout boundary not saved", not saved_by_extension(dict(fallback, duration_s=60)))
    check("missing base timeout not saved", not saved_by_extension(dict(row, timing={"timeout_mode": "dynamic"})))
    check("fixed-mode long run not saved", not saved_by_extension(dict(fallback, timing={"timeout_mode": "fixed", "base_timeout_s": 60})))
    check("cache percentile interpolation", percentile([0, 100], .25) == 25 and percentile([0, 100], .75) == 75)
    check("empty percentile null", percentile([], .5) is None)
    timeout_rows = [dict(row, date="2026-12-17", exit_code=124, exit_class=kind)
                    for kind in ACTIVE_TIMEOUTS + ("timeout_stalled", "timeout")]
    timeout_rows += [dict(row, date="2026-12-18"), dict(row, date="2026-12-18", timing=fallback["timing"])]
    daily = daily_timeouts(timeout_rows)
    cutover = timeout_cutover(daily)
    check("daily chronological ordering", [r["date"] for r in daily] == ["2026-12-17", "2026-12-18"])
    check("timeout classes partition all timeouts", daily[0]["timeout_total"] == 5 and daily[0]["timeout_unclassified"] == 1)
    check("saved count excludes failures and does not double count", daily[0]["saved_by_extension_n"] == 0 and daily[1]["saved_by_extension_n"] == 2)
    check("cutover inclusive post boundary", cutover["pre"]["n"] == 5 and cutover["post"]["n"] == 2)
    check("two-proportion significance uses erfc", abs(cutover["test"]["z_stat"] - math.sqrt(7)) < 1e-12 and abs(cutover["test"]["p_value"] - math.erfc(math.sqrt(3.5))) < 1e-12)
    check("zero post rate has no finite reduction factor", cutover["reduction_factor"] is None)
    check("absent cohort has no significance estimate", timeout_cutover([])["test"]["p_value"] is None)
    same = timeout_cutover(daily_timeouts([dict(row, date="2026-12-17"), dict(row, date="2026-12-18")]))
    check("identical zero timeout rates yield p one", same["test"]["p_value"] == 1)
    positive = timeout_cutover(daily_timeouts([dict(row, date="2026-12-17", exit_code=124, exit_class="timeout"), dict(row, date="2026-12-18", exit_code=124, exit_class="timeout"), dict(row, date="2026-12-18")]))
    check("finite reduction factor", positive["reduction_factor"] == 2)
    review_id = "r_1797600001_abcdef"
    review = dict(base, run_id=review_id, workflow_stage="review", role="review", started_at=now-50)
    event = {"ev": "verdict", "workflow_id": wid, "round_num": 1, "verdict": "changes_required",
             "review_run_id": review_id, "artifact_run_ids": [rid], "source": "inspector", "ts": now-9}
    claimed = dict(base, outcome="clean", outcome_source="orchestrator")
    members = ordered_runs([claimed, review])
    workflows = export_workflows(members, [event], {}, "test-salt", orchestration)
    check("workflow whitelist exact", set(workflows[0]) == set(WORKFLOW_FIELDS))
    check("workflow hash joins runs", workflows[0]["wf_hash"] == row["workflow_hash"])
    check("workflow negative review captured", workflows[0]["first_r1"] == "changes_required" and workflows[0]["observed_rework"])
    check("workflow missing verdict flag", export_workflows(members, [], {}, "s", orchestration)[0]["has_missing_r1_verdict"])
    check("poisoned workflow not scored", export_workflows([dict(claimed, workflow_meta_conflict=True)], [], {}, "s", orchestration)[0]["closure"] == "quarantined")
    older = dict(claimed, run_id="old", workflow_id=None, started_at=now-400*86400, ts=now-400*86400)
    overclaim = overclaim_statistics(members, [older] + members, [event], {}, orchestration, now)
    exact = orchestration.derive_combined_outcomes(members, [event])["summary"]
    check("outcome summary exact", {k: overclaim[k] for k in exact} == exact)
    check("all-time cohort separate", overclaim["all_time_summary"]["total_runs"] == 3 and overclaim["total_runs"] == 2)
    check("explicit workflow cohort separate", overclaim["all_time_explicit_workflow_summary"]["total_runs"] == 2)
    check("overclaim is reviewer downgrade", overclaim["orchestrator_overclaim_n"] == 1)
    check("coverage strips raw unlinked identifiers", "unlinked_runs" not in overclaim["composition_coverage"] and not pii_hits(overclaim))
    many = ordered_runs(members + [dict(claimed, run_id="extra{:03d}".format(i), started_at=now+i+1, workflow_id=None) for i in range(201)])
    recent = overclaim_statistics(many, many, [event], {}, orchestration, now)
    expected_recent = orchestration.derive_combined_outcomes(many, [event], summary_run_ids={r["run_id"] for r in many[-200:]})["summary"]
    check("recent 200 uses complete verdict membership", recent["recent_200_summary"] == expected_recent and expected_recent["total_runs"] == 200)
    cache = {"files": {home_user + "/private.jsonl": {"session_id": "secret", "buckets": [
        {"provider": "test", "turns": 2, "tokens": 1000000, "cost": 1.5},
        {"provider": "test", "turns": 3, "tokens": 500000, "cost": .5}]}}}
    totals = cli_history_totals(cache)
    check("history aggregates cached buckets without filenames", totals["grand_total"] == {"turns": 5, "tokens_m": 1.5, "api_eq_usd": 2} and not pii_hits(totals))
    pool = group_statistics([row, dict(row, cost_api_eq=None, warm_cache_hit_pct=None)], "pool")[0]
    check("pool missing telemetry excluded from denominators", pool["priced_n"] == 1 and pool["cache_n"] == 1 and pool["n"] == 2)
    scratch = os.environ.get("AGY_SCRATCH")
    if not scratch:
        raise ValueError("AGY_SCRATCH must be set for temporary self-test exports")
    with tempfile.TemporaryDirectory(prefix="export-traces-test-", dir=scratch) as temporary:
        root = Path(temporary)
        forbidden = root / "must-not-exist"
        try:
            with read_only_inputs():
                forbidden.write_text("denied", encoding="utf-8")
        except PermissionError:
            pass
        check("read-only guard prevents writes", not forbidden.exists())
        injected = root / "injected.json"
        for value in (home_user, test_email, wid):
            injected.write_text(json.dumps({"safe": value}), encoding="utf-8")
            caught = False
            try:
                audit_files([injected])
            except PIIError:
                caught = True
            check("post-export disk scanner rejects PII", caught)
        injected.write_text('{"safe":"\\u002fUsers/alice"}', encoding="utf-8")
        caught = False
        try:
            audit_files([injected])
        except PIIError:
            caught = True
        check("scanner decodes escaped JSON strings", caught)
        safe_runs = export_runs(members, outcomes, "test-salt", orchestration)
        summary = build_summary(safe_runs, members, [older] + members, [event], {}, cache, orchestration, now)
        check("clean synthetic export audit", write_export(root / "clean", safe_runs, workflows, summary)["hits"] == 0)
        empty = build_summary([], [], [], [], {}, {"files": {}}, orchestration, now)
        check("empty export and missing telemetry supported", write_export(root / "empty", [], [], empty)["hits"] == 0 and empty["dataset"]["median_warm_cache_hit_pct"] is None)
        caught = False
        try:
            write_export(root / "unsafe", [dict(row, agent_id=home_user)], [], summary)
        except PIIError:
            caught = True
        check("pre-export audit prevents sensitive file creation", caught and not (root / "unsafe").exists())
    print("Self-test: {0}/{0} checks passed; pii_audit hits=0.".format(checks))
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--budget-dir", default="~/.cache/agent-budget")
    parser.add_argument("--salt-seed", default="fixed-paper-v1")
    parser.add_argument("--fleet-scripts", default=DEFAULT_FLEET_SCRIPTS)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    budget_dir = Path(args.budget_dir).expanduser().resolve()
    fleet_scripts = Path(args.fleet_scripts).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    protected = (budget_dir, fleet_scripts.parent,
                 Path("~/.cache/agent-budget").expanduser().resolve(),
                 Path(DEFAULT_FLEET_SCRIPTS).parent.resolve())
    for root in protected:
        if out_dir == root or root in out_dir.parents:
            parser.error("Output must be outside the read-only input trees")
    os.environ["AGY_BUDGET_DIR"] = str(budget_dir)
    now = time.time()
    with read_only_inputs():
        budget, orchestration, history = load_sources(fleet_scripts)
        if not args.self_test:
            runs = ordered_runs(budget.load_runs(days=365, limit=100000, now=now))
            all_time_runs = ordered_runs(budget.load_runs(limit=None, now=now))
            outcomes = budget.load_outcomes()
            for cohort in (runs, all_time_runs):
                for run in cohort:
                    outcome = outcomes.get(run.get("run_id"), {})
                    run["outcome"] = outcome.get("label", "unrated")
                    run["outcome_source"] = outcome.get("source", "")
            events = budget.load_workflow_events()
            conversations = history.scan_agy_main_conversations(budget_mod=budget, now=now, preloaded_runs=all_time_runs)
            with (budget_dir / "cli-history-cache.json").open(encoding="utf-8") as stream:
                cache = json.load(stream)
    if args.self_test:
        self_test(orchestration)
        return 0
    exported_runs = export_runs(runs, outcomes, args.salt_seed, orchestration)
    workflows = export_workflows(runs, events, conversations, args.salt_seed, orchestration)
    summary = build_summary(exported_runs, runs, all_time_runs, events, conversations, cache, orchestration, now)
    audit = write_export(out_dir, exported_runs, workflows, summary)
    dataset = summary["dataset"]
    saved = sum(row["saved_by_extension_n"] for row in summary["daily_timeouts"])
    print("Exported {runs} runs, {workflows} workflows, {pools} pools; priced={priced}, "
          "api_eq_usd={cost:.6f}; saved_by_extension_n={saved}; pii_audit hits={hits} ({files} files).".format(
              runs=len(exported_runs), workflows=len(workflows), pools=dataset["pools_n"],
              priced=dataset["priced_runs_n"], cost=dataset["total_api_eq_usd"], saved=saved,
              hits=audit["hits"], files=audit["files_scanned"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, AssertionError) as error:
        # Never echo paths or offending telemetry from loader exception messages.
        if isinstance(error, (PIIError, AssertionError)):
            print(str(error), file=sys.stderr)
        else:
            print("Export failed: {} (private details withheld).".format(type(error).__name__), file=sys.stderr)
        sys.exit(1)
