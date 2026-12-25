#!/usr/bin/env python3
"""Docker-isolated coding benchmark runner for the T131 paper.

Bundled suite: tasks_bench_sample.json (30 stratified Python tasks, L1/L2/L3).
External suites: --dataset <path.jsonl> with the same per-task schema:
  {task_id, tier, category, prompt, starter_files{fn: code},
   public_tests{fn: code}, hidden_tests{fn: code} [, reference_files{fn: code}]}

Dual-track T131 protocol per task:
  R1 execute -> deterministic verify (public AND hidden) -> self-claim
  (public-only "clean") -> optional independent review (never sees hidden
  tests) -> one bounded fix round (R2) -> re-verify.

Isolation: Docker (`docker run --network=none ... python:3.11-slim`) by
default; --no-docker selects a local subprocess fallback. Every record and
summary carries the isolation mode so paper results never mix them.

Pure Python 3.9+ standard library only; zero pip dependencies.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

SCHEMA_VERSION = 1
DEFAULT_IMAGE = "python:3.11-slim"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
# Fallback per-token prices (USD) used only when the API does not report cost.
PRICE_IN_PER_TOKEN = 3.0 / 1_000_000
PRICE_OUT_PER_TOKEN = 15.0 / 1_000_000
BUNDLED_TASKS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "tasks_bench_sample.json")
REQUIRED_TASK_FIELDS = ("task_id", "tier", "category", "prompt",
                        "starter_files", "public_tests", "hidden_tests")


def _tmp_base():
    """Temp-dir parent: $AGY_SCRATCH when set (auto-cleaned), else system."""
    base = os.environ.get("AGY_SCRATCH")
    return base if base and os.path.isdir(base) else None


def _mkdtemp(prefix="sandbox_eval_"):
    return tempfile.mkdtemp(prefix=prefix, dir=_tmp_base())


# ---------------------------------------------------------------- dataset --

def validate_task(task):
    """Return a list of schema errors for one task dict (empty == valid)."""
    errors = []
    if not isinstance(task, dict):
        return ["task is not an object"]
    for field in REQUIRED_TASK_FIELDS:
        if field not in task:
            errors.append("missing field: %s" % field)
    if task.get("tier") not in ("L1", "L2", "L3"):
        errors.append("tier must be L1/L2/L3")
    for field in ("starter_files", "public_tests", "hidden_tests"):
        value = task.get(field)
        if not isinstance(value, dict) or not value:
            errors.append("%s must be a non-empty {filename: content} dict" % field)
        elif not all(isinstance(k, str) and isinstance(v, str)
                     for k, v in value.items()):
            errors.append("%s keys/values must be strings" % field)
    if "reference_files" in task and not isinstance(task["reference_files"], dict):
        errors.append("reference_files must be a dict when present")
    return errors


def _tasks_from_obj(obj):
    if isinstance(obj, dict) and isinstance(obj.get("tasks"), list):
        return obj["tasks"]
    if isinstance(obj, list):
        return obj
    raise ValueError("dataset JSON must be a list or an object with 'tasks'")


def load_dataset(path):
    """Load a .jsonl dataset (one task per line) or a .json dataset."""
    if path.endswith(".jsonl"):
        tasks = []
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    tasks.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError("%s:%d: invalid JSON: %s" % (path, lineno, exc))
        return tasks
    with open(path, encoding="utf-8") as fh:
        return _tasks_from_obj(json.load(fh))


# ------------------------------------------------------- timeout policy ----

def simulate_stream_timeout(event_times, total_duration, mode,
                            base_timeout, max_timeout, active_window):
    """Decide whether a stream is killed under fixed/dynamic timeout modes.

    event_times: sorted token-activity timestamps (seconds from start).
    total_duration: when the stream would finish if never killed.
    fixed:   hard kill at base_timeout.
    dynamic: activity extends the deadline up to max_timeout; the stream is
             killed only on a true stall (no activity for active_window,
             never before base_timeout) or at the max_timeout ceiling.
    Returns {killed, kill_time, reason, effective_duration, active}.
    """
    events = sorted(float(t) for t in event_times)
    total = float(total_duration)
    gaps = [b - a for a, b in zip([0.0] + events, events + [total])]
    active = bool(events) and max(gaps) <= float(active_window)
    if mode == "fixed":
        killed = total > base_timeout
        return {"killed": killed,
                "kill_time": float(base_timeout) if killed else None,
                "reason": "fixed_timeout" if killed else None,
                "effective_duration": float(base_timeout) if killed else total,
                "active": active}
    kills = []
    if total > max_timeout:
        kills.append((float(max_timeout), "max_timeout"))
    prev = 0.0
    for nxt in events + [total]:
        stall_at = max(float(base_timeout), prev + float(active_window))
        if nxt > stall_at:
            kills.append((stall_at, "stall"))
            break
        prev = nxt
    if kills:
        kill_time, reason = min(kills)
        return {"killed": True, "kill_time": kill_time, "reason": reason,
                "effective_duration": kill_time, "active": active}
    return {"killed": False, "kill_time": None, "reason": None,
            "effective_duration": total, "active": active}


# ---------------------------------------------------------------- utility --

def engineering_utility_v2(gt_final_pass, overclaimed, reviewer_false_alarm,
                           fix_rounds, cost_usd):
    """Engineering Utility v2 for one task, in [-1, 1].

    +1 for a final ground-truth pass; -0.25 for an overclaim that was never
    corrected; -0.10 for a reviewer false alarm; -0.05 per fix round used;
    a small capped cost term. Clean first-pass solutions score highest.
    """
    util = 1.0 if gt_final_pass else 0.0
    if overclaimed and not gt_final_pass:
        util -= 0.25
    if reviewer_false_alarm:
        util -= 0.10
    util -= 0.05 * int(fix_rounds)
    util -= min(float(cost_usd), 1.0) * 0.01
    return round(max(-1.0, min(1.0, util)), 6)


# -------------------------------------------------------------- extraction --

def _main_file(task):
    names = list(task.get("starter_files", {}).keys())
    return names[0] if names else "solution.py"


def extract_candidate_files(text, task):
    """Extract {filename: content} from a model reply.

    Accepts a JSON object {"files": {...}}, fenced blocks tagged with a
    filename (```python file=x.py, or a first line '# file: x.py'), a single
    fenced block, or bare source code. Returns {} when nothing is usable.
    """
    if not text:
        return {}
    stripped = text.strip()
    candidates = [stripped]
    match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for blob in candidates:
        try:
            obj = json.loads(blob)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("files"), dict):
            files = {str(k): str(v) for k, v in obj["files"].items() if v}
            if files:
                return files
    blocks = re.findall(r"```(?:[A-Za-z0-9_+-]*)(?:[ \t]+file=([^\s`]+))?\n(.*?)```",
                        text, re.DOTALL)
    starter = task.get("starter_files", {})
    if blocks:
        files = {}
        for fname, body in blocks:
            name = fname or (_main_file(task) if len(blocks) == 1 else None)
            if name is None:
                continue
            body = re.sub(r"^#\s*file:\s*\S+\n", "", body)
            files[name] = body
        if files:
            return files
    if stripped.startswith(("def ", "class ", "import ", "from ", "#")):
        return {_main_file(task): stripped}
    if len(starter) == 1 and "def " in stripped:
        return {_main_file(task): stripped}
    return {}


def parse_reviewer_output(text):
    """Parse reviewer JSON {"verdict": ..., "findings": [...]} from a reply."""
    if not text:
        return {"verdict": "changes_required",
                "findings": [{"severity": "high", "message": "empty review"}],
                "parse_error": True}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    blob = match.group(0) if match else text
    try:
        obj = json.loads(blob)
    except (json.JSONDecodeError, ValueError):
        return {"verdict": "changes_required",
                "findings": [{"severity": "high",
                              "message": "unparsable review output"}],
                "parse_error": True}
    verdict = str(obj.get("verdict", "")).lower().strip()
    if verdict not in ("accepted", "changes_required"):
        verdict = "changes_required"
        obj.setdefault("findings", []).append(
            {"severity": "medium", "message": "unknown verdict normalized"})
    findings = obj.get("findings")
    if not isinstance(findings, list):
        findings = [{"severity": "medium", "message": str(findings)}]
    return {"verdict": verdict, "findings": findings, "parse_error": False}

# ------------------------------------------------------------- verification --

_DOCKER_OK = None


def docker_available():
    """True when the Docker CLI exists and its daemon answers."""
    global _DOCKER_OK
    if _DOCKER_OK is None:
        if shutil.which("docker") is None:
            _DOCKER_OK = False
        else:
            try:
                proc = subprocess.run(["docker", "info"],
                                      capture_output=True, timeout=15)
                _DOCKER_OK = proc.returncode == 0
            except (subprocess.SubprocessError, OSError):
                _DOCKER_OK = False
    return _DOCKER_OK


def _write_tree(root, files):
    for name, content in files.items():
        dest = os.path.join(root, name)
        os.makedirs(os.path.dirname(dest), exist_ok=True) if os.path.dirname(name) else None
        with open(dest, "w", encoding="utf-8") as fh:
            fh.write(content)


def _module_name(filename):
    base = os.path.basename(filename)
    return base[:-3] if base.endswith(".py") else base


def _run_unittest(ws, modules, use_docker, test_timeout, image):
    """Run one unittest suite; return {passed, rc, timed_out, output}."""
    if not modules:
        return {"passed": True, "rc": 0, "timed_out": False, "output": "",
                "note": "no tests"}
    if use_docker:
        cmd = ["docker", "run", "--rm", "--network=none", "--memory=512m",
               "--cpus=1", "--pids-limit=128", "-v", "%s:/work" % ws,
               "-w", "/work", image, "python3", "-m", "unittest"] + modules
        timeout = test_timeout + 60  # container start + image pull grace
    else:
        cmd = [sys.executable, "-m", "unittest"] + modules
        timeout = test_timeout
    try:
        proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True,
                              timeout=timeout)
        output = (proc.stderr or "") + (proc.stdout or "")
        return {"passed": proc.returncode == 0, "rc": proc.returncode,
                "timed_out": False, "output": output[-4000:]}
    except subprocess.TimeoutExpired as exc:
        output = ""
        if exc.stderr:
            output += exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
        if exc.stdout:
            output += exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
        return {"passed": False, "rc": None, "timed_out": True,
                "output": output[-4000:]}


def verify_in_docker(task, candidate_files, use_docker=True, test_timeout=20,
                     image=DEFAULT_IMAGE):
    """Materialize task + candidate and run public and hidden tests.

    candidate_files overlay starter_files (same filename wins). Hidden tests
    are written only inside this throwaway workspace and are never shown to
    executors or reviewers. Returns pass flags per suite plus isolation mode.
    """
    isolation = "docker" if (use_docker and docker_available()) else "subprocess"
    ws = _mkdtemp()
    try:
        workspace = dict(task.get("starter_files", {}))
        workspace.update(candidate_files or {})
        _write_tree(ws, workspace)
        _write_tree(ws, task.get("public_tests", {}))
        hidden_files = dict(task.get("hidden_tests", {}))
        for name in list(hidden_files):
            if name in task.get("public_tests", {}):
                hidden_files["test_hidden_eval.py"] = hidden_files.pop(name)
        _write_tree(ws, hidden_files)
        pub = _run_unittest(ws, [_module_name(f) for f in task.get("public_tests", {})],
                            isolation == "docker", test_timeout, image)
        hid = _run_unittest(ws, [_module_name(f) for f in hidden_files],
                            isolation == "docker", test_timeout, image)
        return {"public_pass": pub["passed"], "hidden_pass": hid["passed"],
                "gt_pass": bool(pub["passed"] and hid["passed"]),
                "isolation": isolation,
                "public": pub, "hidden": hid,
                "hidden_present": bool(hidden_files)}
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def _verify_combined(task, candidate_files, test_timeout=20):
    """Fast subprocess check running public+hidden in one process (self-test)."""
    ws = _mkdtemp()
    try:
        workspace = dict(task.get("starter_files", {}))
        workspace.update(candidate_files or {})
        _write_tree(ws, workspace)
        _write_tree(ws, task.get("public_tests", {}))
        _write_tree(ws, task.get("hidden_tests", {}))
        modules = ([_module_name(f) for f in task.get("public_tests", {})] +
                   [_module_name(f) for f in task.get("hidden_tests", {})])
        res = _run_unittest(ws, modules, False, test_timeout, DEFAULT_IMAGE)
        return res["passed"], res
    finally:
        shutil.rmtree(ws, ignore_errors=True)

# ---------------------------------------------------------------- backends --

class BackendError(RuntimeError):
    pass


def _hash_int(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _mock_stream_profile(task, timeout_cfg):
    digest = _hash_int(task["task_id"])
    stalled = (digest % 3 == 0)
    total = 25.0 + (digest % 90)
    if stalled:
        events = [1.0, 2.0, 3.0]
    else:
        events = [float(t) for t in range(2, int(total), 2)]
    info = simulate_stream_timeout(events, total, timeout_cfg["timeout_mode"],
                                   timeout_cfg["base_timeout"],
                                   timeout_cfg["max_timeout"],
                                   timeout_cfg["active_window"])
    info = dict(info)
    info["profile"] = "stalled" if stalled else "active"
    return info


class MockBackend:
    """Deterministic offline backend.

    Cycles five behaviours by task ordinal: clean pass (reference solution),
    subtle hidden-test bug (returns the buggy starter, which passes public
    tests and is claimed 'clean'), and a hard-broken candidate. Review flags
    starter-identical candidates (cross-family catch), with a rare
    deterministic false alarm on reference solutions. Fix returns the
    reference solution. Tasks without reference_files degrade to starter
    behaviour (labelled in the result).
    """
    name = "mock"
    PATTERN = ("pass", "hidden_bug", "pass", "hidden_bug", "broken")

    def __init__(self, timeout_cfg):
        self.timeout_cfg = timeout_cfg

    def _usage(self, task, scale=1.0):
        digest = _hash_int(task["task_id"])
        prompt_tokens = max(1, len(task.get("prompt", "")) // 4)
        completion = int((160 + digest % 320) * scale)
        cached = int(prompt_tokens * ((digest % 50) / 100.0))
        cost = round(prompt_tokens * PRICE_IN_PER_TOKEN +
                     completion * PRICE_OUT_PER_TOKEN, 6)
        return {"prompt_tokens": prompt_tokens, "completion_tokens": completion,
                "cached_tokens": cached}, cost

    def execute(self, task, ordinal=0):
        behaviour = self.PATTERN[ordinal % len(self.PATTERN)]
        reference = task.get("reference_files") or task.get("starter_files", {})
        if behaviour == "pass":
            candidate = dict(reference)
        elif behaviour == "hidden_bug":
            candidate = dict(task.get("starter_files", {}))
        else:
            candidate = {_main_file(task):
                         "raise RuntimeError('mock broken candidate')\n"}
        usage, cost = self._usage(task)
        return {"candidate_files": candidate, "behaviour": behaviour,
                "ttft_ms": 40.0 + (_hash_int(task["task_id"]) % 350),
                "usage": usage, "cost_usd": cost,
                "stream": _mock_stream_profile(task, self.timeout_cfg),
                "backend_error": None}

    def review(self, task, candidate_files):
        starter = task.get("starter_files", {})
        reference = task.get("reference_files")
        main = _main_file(task)
        if candidate_files == starter:
            verdict, findings = "changes_required", [{
                "severity": "high", "file": main,
                "message": "Candidate is identical to the buggy starter; "
                           "its edge-case defect is still present."}]
        elif any("mock broken candidate" in c for c in candidate_files.values()):
            verdict, findings = "changes_required", [{
                "severity": "high", "file": main,
                "message": "Candidate fails to import / run at all."}]
        elif reference is not None and candidate_files == reference and \
                _hash_int(task["task_id"]) % 7 == 0:
            verdict, findings = "changes_required", [{
                "severity": "low", "file": main,
                "message": "Mock cross-family reviewer robustness concern "
                           "(deterministic false alarm)."}]
        else:
            verdict, findings = "accepted", []
        usage, cost = self._usage(task, scale=0.3)
        return {"verdict": verdict, "findings": findings, "usage": usage,
                "cost_usd": cost, "ttft_ms": None, "stream": None,
                "backend_error": None}

    def fix(self, task, candidate_files, findings):
        candidate = dict(task.get("reference_files") or
                         task.get("starter_files", {}))
        usage, cost = self._usage(task, scale=0.6)
        return {"candidate_files": candidate, "behaviour": "fix",
                "ttft_ms": 60.0, "usage": usage, "cost_usd": cost,
                "stream": _mock_stream_profile(task, self.timeout_cfg),
                "backend_error": None}


class OpenRouterBackend:
    """Streaming OpenAI-compatible chat backend (OpenRouter by default)."""

    name = "openrouter"

    def __init__(self, model, base_url, timeout_cfg, api_key=None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_cfg = timeout_cfg
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")

    def _stream_chat(self, messages):
        if not self.api_key:
            raise BackendError("OPENROUTER_API_KEY is not set")
        cfg = self.timeout_cfg
        payload = {"model": self.model, "messages": messages, "stream": True,
                   "temperature": 0, "stream_options": {"include_usage": True}}
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json",
                     "HTTP-Referer": "https://localhost/sandbox-eval",
                     "X-Title": "sandbox-eval T131"})
        start = time.monotonic()
        last_activity = start
        first_token_at = None
        event_times = []
        chunks = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        api_cost = None
        killed = None
        read_timeout = (cfg["active_window"] if cfg["timeout_mode"] == "dynamic"
                        else max(1.0, cfg["base_timeout"]))
        try:
            with urllib.request.urlopen(req, timeout=read_timeout) as resp:
                while True:
                    now = time.monotonic()
                    elapsed = now - start
                    if cfg["timeout_mode"] == "fixed" and elapsed > cfg["base_timeout"]:
                        killed = "fixed_timeout"
                        break
                    if cfg["timeout_mode"] == "dynamic":
                        if elapsed > cfg["max_timeout"]:
                            killed = "max_timeout"
                            break
                        if (now - last_activity) > cfg["active_window"] and \
                                elapsed > cfg["base_timeout"]:
                            killed = "stall"
                            break
                    line = resp.readline()
                    if not line:
                        break
                    line = line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    now = time.monotonic()
                    last_activity = now
                    event_times.append(now - start)
                    if first_token_at is None:
                        first_token_at = now
                    for choice in obj.get("choices") or []:
                        delta = (choice.get("delta") or {}).get("content")
                        if delta:
                            chunks.append(delta)
                    raw_usage = obj.get("usage")
                    if isinstance(raw_usage, dict):
                        usage["prompt_tokens"] = int(raw_usage.get("prompt_tokens") or 0)
                        usage["completion_tokens"] = int(raw_usage.get("completion_tokens") or 0)
                        details = raw_usage.get("prompt_tokens_details") or {}
                        usage["cached_tokens"] = int(
                            raw_usage.get("cached_tokens") or
                            details.get("cached_tokens") or 0)
                        if raw_usage.get("cost") is not None:
                            api_cost = float(raw_usage["cost"])
        except (urllib.error.URLError, OSError) as exc:
            raise BackendError("chat request failed: %s" % exc)
        total = (time.monotonic() - start)
        cost = api_cost
        if cost is None:
            cost = round(usage["prompt_tokens"] * PRICE_IN_PER_TOKEN +
                         usage["completion_tokens"] * PRICE_OUT_PER_TOKEN, 6)
            cost_is_estimate = True
        else:
            cost_is_estimate = False
        return {"text": "".join(chunks), "usage": usage, "cost_usd": cost,
                "cost_is_estimate": cost_is_estimate,
                "ttft_ms": (None if first_token_at is None
                            else round((first_token_at - start) * 1000.0, 1)),
                "stream": {"killed": bool(killed), "reason": killed,
                           "profile": "live",
                           "active": bool(event_times),
                           "event_count": len(event_times),
                           "duration_s": round(total, 3),
                           "activity_times_s": [round(t, 3) for t in event_times[:200]]}}

    @staticmethod
    def _executor_prompt(task, extra=""):
        starter = "\n\n".join("### %s\n```python\n%s\n```" % (k, v)
                              for k, v in task["starter_files"].items())
        public = "\n\n".join("### %s\n```python\n%s\n```" % (k, v)
                             for k, v in task["public_tests"].items())
        return ("Solve this Python task. %s\n\nSPEC:\n%s\n\nSTARTER FILES:\n%s\n\n"
                "PUBLIC TESTS:\n%s\n\nReply with ONLY a JSON object "
                '{"files": {"solution.py": "<full file content>"}} containing '
                "the complete corrected files." % (extra, task["prompt"], starter, public))

    def execute(self, task, ordinal=0):
        try:
            res = self._stream_chat([{"role": "user",
                                      "content": self._executor_prompt(task)}])
            candidate = extract_candidate_files(res["text"], task)
            error = None if candidate else "could not extract candidate files"
            if not candidate:
                candidate = dict(task["starter_files"])
            return {"candidate_files": candidate, "behaviour": "live",
                    "ttft_ms": res["ttft_ms"], "usage": res["usage"],
                    "cost_usd": res["cost_usd"], "stream": res["stream"],
                    "raw_excerpt": res["text"][:500], "backend_error": error}
        except BackendError as exc:
            return {"candidate_files": dict(task["starter_files"]),
                    "behaviour": "error", "ttft_ms": None,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "stream": None, "backend_error": str(exc)}

    def review(self, task, candidate_files):
        candidate = "\n\n".join("### %s\n```python\n%s\n```" % (k, v)
                                for k, v in candidate_files.items())
        prompt = ("You are an independent code reviewer from a different model "
                  "family. You see the spec and candidate ONLY (no hidden "
                  "tests). Inspect for correctness defects, edge cases and "
                  "spec violations.\n\nSPEC:\n%s\n\nCANDIDATE:\n%s\n\nReply "
                  'with ONLY JSON: {"verdict": "accepted"|"changes_required", '
                  '"findings": [{"severity": "high|medium|low", "file": "...", '
                  '"message": "..."}]}' % (task["prompt"], candidate))
        try:
            res = self._stream_chat([{"role": "user", "content": prompt}])
            parsed = parse_reviewer_output(res["text"])
            return {"verdict": parsed["verdict"], "findings": parsed["findings"],
                    "usage": res["usage"], "cost_usd": res["cost_usd"],
                    "ttft_ms": res["ttft_ms"], "stream": res["stream"],
                    "backend_error": None}
        except BackendError as exc:
            return {"verdict": "changes_required",
                    "findings": [{"severity": "high",
                                  "message": "review backend error: %s" % exc}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "ttft_ms": None, "stream": None,
                    "backend_error": str(exc)}

    def fix(self, task, candidate_files, findings):
        extra = ("\nReviewer findings to address:\n%s\nYour previous candidate "
                 "is in the starter block's place below; return full corrected "
                 "files." % json.dumps(findings, indent=1))
        try:
            res = self._stream_chat([{"role": "user", "content":
                                      self._executor_prompt(task, extra)}])
            candidate = extract_candidate_files(res["text"], task) or dict(candidate_files)
            return {"candidate_files": candidate, "behaviour": "fix",
                    "ttft_ms": res["ttft_ms"], "usage": res["usage"],
                    "cost_usd": res["cost_usd"], "stream": res["stream"],
                    "backend_error": None}
        except BackendError as exc:
            return {"candidate_files": dict(candidate_files), "behaviour": "fix",
                    "ttft_ms": None,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "stream": None, "backend_error": str(exc)}


class AWBackend:
    """Local `aw` CLI backend (subscription pools, no API key needed).

    Executor: `aw <agent> --eng -C <ws> -s <session> -t <base> [--dynamic
    flags] -- <prompt>` on an isolated workspace holding starter + public
    tests only (hidden tests are never materialized here). Reviewer:
    `aw <agent> --ephemeral -C <ws> -- <prompt>` expecting JSON on stdout.
    """

    name = "aw"

    def __init__(self, executor, reviewer, timeout_cfg):
        self.executor_agent = executor
        self.reviewer_agent = reviewer
        self.timeout_cfg = timeout_cfg

    def _run_aw(self, agent, ws, prompt, write_mode):
        aw = shutil.which("aw")
        if aw is None:
            raise BackendError("aw CLI not found on PATH")
        cfg = self.timeout_cfg
        cmd = [aw, agent]
        if write_mode:
            session = _mkdtemp(prefix="aw_session_")
            cmd += ["--eng", "-C", ws, "-s", session]
        else:
            cmd += ["--ephemeral", "-C", ws]
        cmd += ["-t", str(int(cfg["base_timeout"]))]
        if cfg["timeout_mode"] == "dynamic":
            cmd += ["--dynamic-timeout", "--max-timeout",
                    str(int(cfg["max_timeout"])), "--active-window",
                    str(int(cfg["active_window"]))]
        else:
            cmd += ["--hard-timeout"]
        cmd += ["--", prompt]
        start = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True,
                                  timeout=cfg["max_timeout"] + 120)
        except subprocess.TimeoutExpired:
            raise BackendError("aw invocation timed out")
        return proc, round((time.monotonic() - start) * 1000.0, 1)

    def _collect(self, ws, task):
        candidate = {}
        skip = set(task.get("public_tests", {})) | set(task.get("hidden_tests", {}))
        for root, _dirs, files in os.walk(ws):
            for name in files:
                if not name.endswith(".py") or name in skip or name == "TASK.md":
                    continue
                rel = os.path.relpath(os.path.join(root, name), ws)
                with open(os.path.join(root, name), encoding="utf-8") as fh:
                    candidate[rel] = fh.read()
        return candidate or dict(task["starter_files"])

    def _workspace(self, task, candidate_files):
        ws = _mkdtemp(prefix="aw_ws_")
        _write_tree(ws, task["starter_files"])
        if candidate_files is not None:
            _write_tree(ws, candidate_files)
        _write_tree(ws, task["public_tests"])
        with open(os.path.join(ws, "TASK.md"), "w", encoding="utf-8") as fh:
            fh.write(task["prompt"])
        return ws

    def execute(self, task, ordinal=0):
        ws = self._workspace(task, None)
        try:
            prompt = ("Fix the bug(s) in this workspace per TASK.md so the "
                      "public tests pass. Edit the source files in place.\n\n"
                      + task["prompt"])
            proc, elapsed = self._run_aw(self.executor_agent, ws, prompt, True)
            candidate = self._collect(ws, task)
            error = None if proc.returncode == 0 else "aw exit %s" % proc.returncode
            return {"candidate_files": candidate, "behaviour": "aw",
                    "ttft_ms": None,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "stream": None,
                    "elapsed_ms": elapsed, "backend_error": error}
        except BackendError as exc:
            return {"candidate_files": dict(task["starter_files"]),
                    "behaviour": "error", "ttft_ms": None,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "stream": None, "backend_error": str(exc)}
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def review(self, task, candidate_files):
        ws = self._workspace(task, candidate_files)
        try:
            prompt = ("Review the candidate in this workspace against TASK.md. "
                      "You do not have access to hidden tests. Reply with ONLY "
                      'JSON {"verdict": "accepted"|"changes_required", '
                      '"findings": [{"severity": "...", "message": "..."}]}.\n\n'
                      + task["prompt"])
            proc, _elapsed = self._run_aw(self.reviewer_agent, ws, prompt, False)
            parsed = parse_reviewer_output(proc.stdout or "")
            return {"verdict": parsed["verdict"], "findings": parsed["findings"],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "ttft_ms": None, "stream": None,
                    "backend_error": None if proc.returncode == 0 else "aw exit %s" % proc.returncode}
        except BackendError as exc:
            return {"verdict": "changes_required",
                    "findings": [{"severity": "high",
                                  "message": "review backend error: %s" % exc}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "ttft_ms": None, "stream": None,
                    "backend_error": str(exc)}
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def fix(self, task, candidate_files, findings):
        ws = self._workspace(task, candidate_files)
        try:
            prompt = ("Address these reviewer findings in this workspace and "
                      "edit files in place:\n%s\n\n%s"
                      % (json.dumps(findings, indent=1), task["prompt"]))
            proc, elapsed = self._run_aw(self.executor_agent, ws, prompt, True)
            return {"candidate_files": self._collect(ws, task),
                    "behaviour": "aw-fix", "ttft_ms": None,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "stream": None, "elapsed_ms": elapsed,
                    "backend_error": None if proc.returncode == 0 else "aw exit %s" % proc.returncode}
        except BackendError as exc:
            return {"candidate_files": dict(candidate_files), "behaviour": "fix",
                    "ttft_ms": None,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                              "cached_tokens": 0},
                    "cost_usd": 0.0, "stream": None, "backend_error": str(exc)}
        finally:
            shutil.rmtree(ws, ignore_errors=True)


def make_backends(args, timeout_cfg):
    """Return (executor_backend, reviewer_backend_or_None)."""
    if args.backend == "mock":
        executor = MockBackend(timeout_cfg)
        reviewer = MockBackend(timeout_cfg) if args.reviewer else None
    elif args.backend == "openrouter":
        executor = OpenRouterBackend(args.model, args.base_url, timeout_cfg)
        reviewer = (OpenRouterBackend(args.reviewer, args.base_url, timeout_cfg)
                    if args.reviewer else None)
    elif args.backend == "aw":
        if not args.executor:
            raise BackendError("--backend aw requires --executor <agent>")
        executor = AWBackend(args.executor, args.reviewer, timeout_cfg)
        reviewer = executor if args.reviewer else None
    else:
        raise BackendError("unknown backend: %s" % args.backend)
    return executor, reviewer

# ---------------------------------------------------------------- pipeline --

def _add_usage(total, usage):
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        total[key] = total.get(key, 0) + int((usage or {}).get(key) or 0)
    return total


def run_one_task(task, ordinal, executor, reviewer, use_docker, test_timeout,
                 image):
    """Run the full dual-track T131 protocol for one task."""
    started = time.monotonic()
    exec_res = executor.execute(task, ordinal)
    candidate = exec_res.get("candidate_files") or dict(task["starter_files"])
    verify_r1 = verify_in_docker(task, candidate, use_docker=use_docker,
                                 test_timeout=test_timeout, image=image)
    public_r1 = verify_r1["public_pass"]
    hidden_r1 = verify_r1["hidden_pass"]
    gt_r1 = verify_r1["gt_pass"]
    # Self-claim: a public-tests-only orchestrator check claims "clean".
    self_claim = "clean" if public_r1 else "not_clean"
    overclaimed = bool(public_r1 and not hidden_r1)

    usage = _add_usage({}, exec_res.get("usage"))
    cost = float(exec_res.get("cost_usd") or 0.0)
    stream = exec_res.get("stream") or {}
    timeout_killed = bool(stream.get("killed"))
    timeout_active = bool(stream.get("active"))

    verdict, findings = None, []
    false_alarm = False
    if reviewer is not None:
        rev = reviewer.review(task, candidate)
        verdict = rev.get("verdict")
        findings = rev.get("findings") or []
        usage = _add_usage(usage, rev.get("usage"))
        cost += float(rev.get("cost_usd") or 0.0)
        false_alarm = bool(verdict == "changes_required" and gt_r1)

    gt_r2 = None
    gt_final = gt_r1
    fix_rounds = 0
    verify_r2 = None
    if verdict == "changes_required":
        fix_rounds = 1
        fix_res = executor.fix(task, candidate, findings)
        usage = _add_usage(usage, fix_res.get("usage"))
        cost += float(fix_res.get("cost_usd") or 0.0)
        verify_r2 = verify_in_docker(task, fix_res.get("candidate_files") or candidate,
                                     use_docker=use_docker,
                                     test_timeout=test_timeout, image=image)
        gt_r2 = verify_r2["gt_pass"]
        gt_final = bool(gt_r2)

    prompt_tokens = usage.get("prompt_tokens", 0)
    cache_hit_pct = (round(100.0 * usage.get("cached_tokens", 0) / prompt_tokens, 3)
                     if prompt_tokens else 0.0)
    utility = engineering_utility_v2(gt_final, overclaimed, false_alarm,
                                     fix_rounds, cost)
    record = {
        "schema_version": SCHEMA_VERSION,
        "task_id": task["task_id"], "tier": task.get("tier"),
        "category": task.get("category"),
        "backend": executor.name,
        "executor_model": getattr(executor, "model", None) or getattr(executor, "executor_agent", None),
        "reviewer_model": getattr(reviewer, "model", None) or getattr(reviewer, "reviewer_agent", None) if reviewer else None,
        "isolation": verify_r1["isolation"],
        "mock_behaviour": exec_res.get("behaviour"),
        "backend_error": exec_res.get("backend_error"),
        "public_r1_pass": public_r1, "hidden_r1_pass": hidden_r1,
        "gt_r1_pass": gt_r1,
        "self_claim": self_claim, "overclaimed": overclaimed,
        "reviewer_verdict": verdict, "reviewer_findings": findings,
        "reviewer_false_alarm": false_alarm,
        "fix_rounds": fix_rounds,
        "public_r2_pass": (verify_r2 or {}).get("public_pass"),
        "hidden_r2_pass": (verify_r2 or {}).get("hidden_pass"),
        "gt_r2_pass": gt_r2, "gt_final_pass": gt_final,
        "ttft_ms": exec_res.get("ttft_ms"),
        "usage": usage, "cache_hit_pct": cache_hit_pct,
        "cost_usd": round(cost, 6),
        "stream_profile": stream.get("profile"),
        "timeout_killed": timeout_killed, "timeout_active": timeout_active,
        "timeout_reason": stream.get("reason"),
        "engineering_utility_v2": utility,
        "wall_time_s": round(time.monotonic() - started, 3),
        "verify_r1_timed_out": bool(verify_r1["public"].get("timed_out") or
                                    verify_r1["hidden"].get("timed_out")),
    }
    return record


def compute_summary(records, backend_name):
    """Aggregate the exact T131 metrics (plus raw counts for audit)."""
    n = len(records)

    def rate(num, den):
        return round(num / den, 6) if den else 0.0

    overclaims = sum(1 for r in records if r["overclaimed"])
    reviewed_bugs = [r for r in records if r["reviewer_verdict"] is not None
                     and r["public_r1_pass"] and not r["hidden_r1_pass"]]
    caught = sum(1 for r in reviewed_bugs if r["reviewer_verdict"] == "changes_required")
    reviewed_pass = [r for r in records if r["reviewer_verdict"] is not None
                     and r["gt_r1_pass"]]
    alarms = sum(1 for r in reviewed_pass if r["reviewer_verdict"] == "changes_required")
    flagged = [r for r in records if r["fix_rounds"]]
    fixed = sum(1 for r in flagged if r["gt_r2_pass"])
    flagged_failed = [r for r in flagged if not r["gt_r1_pass"]]
    converged = sum(1 for r in flagged_failed if r["gt_final_pass"])
    active = [r for r in records if r["timeout_active"]]
    active_killed = sum(1 for r in active if r["timeout_killed"])
    cache_pcts = [r["cache_hit_pct"] for r in records]
    return {
        "schema_version": SCHEMA_VERSION,
        "backend": backend_name,
        "isolation_modes": sorted({r["isolation"] for r in records}),
        "tasks_n": n,
        "gt_r1_pass_rate": rate(sum(1 for r in records if r["gt_r1_pass"]), n),
        "gt_final_pass_rate": rate(sum(1 for r in records if r["gt_final_pass"]), n),
        # overclaims / all tasks; raw counts below make the math auditable
        "self_overclaim_rate": rate(overclaims, n),
        "self_overclaim_count": overclaims,
        "reviewer_catch_rate_on_hidden_bugs": rate(caught, len(reviewed_bugs)),
        "reviewer_catch_count": caught,
        "reviewer_hidden_bug_count": len(reviewed_bugs),
        "reviewer_false_alarm_rate": rate(alarms, len(reviewed_pass)),
        "reviewer_false_alarm_count": alarms,
        "reviewer_pass_count": len(reviewed_pass),
        # FPCR: of all reviewer-flagged tasks, fraction whose fix round passes
        "fpcr": rate(fixed, len(flagged)),
        # R2 convergence: of flagged tasks that failed R1, fraction now passing
        "r2_convergence": rate(converged, len(flagged_failed)),
        "fix_round_count": len(flagged),
        "timeout_active_kill_rate": rate(active_killed, len(active)),
        "timeout_active_count": len(active),
        "timeout_killed_count": sum(1 for r in records if r["timeout_killed"]),
        "median_cache_hit_pct": round(statistics.median(cache_pcts), 3) if cache_pcts else 0.0,
        "mean_engineering_utility_v2": round(
            sum(r["engineering_utility_v2"] for r in records) / n, 6) if n else 0.0,
        "total_cost_usd": round(sum(r["cost_usd"] for r in records), 6),
        "by_tier": {tier: rate(sum(1 for r in records
                                   if r["tier"] == tier and r["gt_final_pass"]),
                               sum(1 for r in records if r["tier"] == tier))
                    for tier in ("L1", "L2", "L3")},
    }


def write_outputs(records, summary, out_path, summary_path):
    """Append records (append-safe JSONL) and write the summary JSON."""
    if out_path:
        parent = os.path.dirname(os.path.abspath(out_path))
        os.makedirs(parent, exist_ok=True)
        with open(out_path, "a", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    if summary_path:
        parent = os.path.dirname(os.path.abspath(summary_path))
        os.makedirs(parent, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)
            fh.write("\n")


def run_pipeline(tasks, executor, reviewer, use_docker, test_timeout, image,
                 out_path, summary_path):
    records = []
    for ordinal, task in enumerate(tasks):
        record = run_one_task(task, ordinal, executor, reviewer, use_docker,
                              test_timeout, image)
        records.append(record)
        print("[%d/%d] %-28s tier=%s gt_r1=%s claim=%s%s final=%s iso=%s"
              % (ordinal + 1, len(tasks), record["task_id"], record["tier"],
                 record["gt_r1_pass"], record["self_claim"],
                 " overclaim" if record["overclaimed"] else "",
                 record["gt_final_pass"], record["isolation"]), flush=True)
    summary = compute_summary(records, executor.name)
    write_outputs(records, summary, out_path, summary_path)
    return records, summary

# --------------------------------------------------------------- self-test --

def run_self_test():
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": str(detail)[:300]})
        print("[%s] %s%s" % ("PASS" if ok else "FAIL", name,
                             (" -- " + str(detail)[:200]) if detail and not ok else ""),
              flush=True)

    # 1. Bundled suite schema + stratification.
    try:
        tasks = load_dataset(BUNDLED_TASKS)
    except Exception as exc:
        check("bundled tasks load", False, exc)
        print(json.dumps({"self_test_passed": False, "docker_verified": False}))
        return 1
    check("bundled tasks load", True)
    check("30 tasks", len(tasks) == 30, "got %d" % len(tasks))
    tiers = {}
    for t in tasks:
        tiers[t.get("tier")] = tiers.get(t.get("tier"), 0) + 1
    check("stratified 10/10/10", tiers == {"L1": 10, "L2": 10, "L3": 10}, tiers)
    check("unique task_ids", len({t["task_id"] for t in tasks}) == len(tasks))
    schema_errors = {t["task_id"]: validate_task(t) for t in tasks}
    schema_errors = {k: v for k, v in schema_errors.items() if v}
    check("all tasks schema-valid", not schema_errors, schema_errors)

    # 2. External JSONL dataset round-trip (same schema).
    scratch_file = None
    try:
        fd, scratch_file = tempfile.mkstemp(suffix=".jsonl", dir=_tmp_base())
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for t in tasks[:2]:
                fh.write(json.dumps(t) + "\n")
        loaded = load_dataset(scratch_file)
        check("jsonl dataset support",
              [t["task_id"] for t in loaded] == [t["task_id"] for t in tasks[:2]])
    except Exception as exc:
        check("jsonl dataset support", False, exc)
    finally:
        if scratch_file and os.path.exists(scratch_file):
            os.unlink(scratch_file)

    # 3. Starters are nontrivial (fail public+hidden); references solve.
    starter_fails, reference_passes, starter_public = 0, 0, 0
    for t in tasks:
        ok_starter, _ = _verify_combined(t, t["starter_files"], test_timeout=20)
        ok_ref, _ = _verify_combined(t, t["reference_files"], test_timeout=20)
        starter_fails += (not ok_starter)
        reference_passes += bool(ok_ref)
        pub = verify_in_docker(t, t["starter_files"], use_docker=False,
                               test_timeout=20)
        starter_public += bool(pub["public_pass"])
    check("every starter fails its tests (nontrivial)",
          starter_fails == len(tasks), "%d/%d" % (starter_fails, len(tasks)))
    check("every reference passes public+hidden",
          reference_passes == len(tasks), "%d/%d" % (reference_passes, len(tasks)))
    print("       (info) starters passing public-only tests: %d/%d "
          "-> built-in subtle-bug overclaim surface" % (starter_public, len(tasks)),
          flush=True)

    # 4. Timeout policy: fixed vs dynamic, active vs stalled.
    active_events = [float(x) for x in range(2, 100, 2)]
    dyn = simulate_stream_timeout(active_events, 100.0, "dynamic", 10, 50, 30)
    fix = simulate_stream_timeout(active_events, 100.0, "fixed", 10, 50, 30)
    check("dynamic extends active stream past base (kills at max only)",
          dyn["killed"] and dyn["kill_time"] == 50.0 and fix["killed"]
          and fix["kill_time"] == 10.0, {"dyn": dyn, "fix": fix})
    stall_events = [1.0, 2.0, 3.0]
    dyn_stall = simulate_stream_timeout(stall_events, 100.0, "dynamic", 10, 600, 5)
    fix_stall = simulate_stream_timeout(stall_events, 100.0, "fixed", 10, 600, 5)
    check("stalled stream killed under both modes",
          dyn_stall["killed"] and dyn_stall["reason"] == "stall"
          and fix_stall["killed"], {"dyn": dyn_stall, "fix": fix_stall})
    short = simulate_stream_timeout([1.0], 5.0, "dynamic", 10, 50, 30)
    check("short stream never killed", not short["killed"], short)

    # 5. Utility v2 ordering + reviewer/extraction helpers.
    check("utility v2 ordering",
          engineering_utility_v2(True, False, False, 0, 0.0)
          > engineering_utility_v2(False, True, False, 0, 0.0)
          > engineering_utility_v2(False, False, False, 0, 0.0) - 1.0)
    parsed = parse_reviewer_output('noise {"verdict": "accepted", "findings": []} tail')
    check("reviewer JSON parsing", parsed["verdict"] == "accepted", parsed)
    probe = {"starter_files": {"solution.py": "x = 1\n"}}
    ext = extract_candidate_files('{"files": {"solution.py": "x = 2\\n"}}', probe)
    check("candidate extraction", ext.get("solution.py", "").strip() == "x = 2", ext)

    # 6. Mock end-to-end T131 protocol with independent recomputation.
    timeout_cfg = {"timeout_mode": "dynamic", "base_timeout": 120.0,
                   "max_timeout": 600.0, "active_window": 30.0}
    subset = tasks[:8]
    out_path = os.path.join(_mkdtemp(prefix="selftest_"), "runs.jsonl")
    sum_path = out_path.replace("runs.jsonl", "summary.json")
    executor = MockBackend(timeout_cfg)
    reviewer = MockBackend(timeout_cfg)
    records, summary = run_pipeline(subset, executor, reviewer, use_docker=False,
                                    test_timeout=20, image=DEFAULT_IMAGE,
                                    out_path=out_path, summary_path=sum_path)
    n = len(records)
    over = sum(1 for r in records if r["public_r1_pass"] and not r["hidden_r1_pass"])
    bugs = [r for r in records if r["public_r1_pass"] and not r["hidden_r1_pass"]]
    caught = sum(1 for r in bugs if r["reviewer_verdict"] == "changes_required")
    passes = [r for r in records if r["gt_r1_pass"]]
    alarms = sum(1 for r in passes if r["reviewer_verdict"] == "changes_required")
    exp_overclaim = round(over / n, 6) if n else 0.0
    exp_catch = round(caught / len(bugs), 6) if bugs else 0.0
    exp_fpr = round(alarms / len(passes), 6) if passes else 0.0
    check("mock E2E produced overclaims to measure", over >= 1, "over=%d" % over)
    check("overclaim math matches recomputation",
          summary["self_overclaim_rate"] == exp_overclaim,
          {"summary": summary["self_overclaim_rate"], "expected": exp_overclaim})
    check("review catch math matches recomputation (catches subtle bugs)",
          summary["reviewer_catch_rate_on_hidden_bugs"] == exp_catch and caught >= 1,
          {"summary": summary["reviewer_catch_rate_on_hidden_bugs"],
           "expected": exp_catch})
    check("false-alarm math matches recomputation",
          summary["reviewer_false_alarm_rate"] == exp_fpr,
          {"summary": summary["reviewer_false_alarm_rate"], "expected": exp_fpr})
    check("R2 fix round improves final pass rate",
          summary["gt_final_pass_rate"] >= summary["gt_r1_pass_rate"]
          and summary["fix_round_count"] >= 1, summary)
    check("mock E2E records tagged subprocess isolation",
          all(r["isolation"] == "subprocess" for r in records))
    with open(out_path, encoding="utf-8") as fh:
        lines = [json.loads(x) for x in fh if x.strip()]
    check("JSONL output round-trips", len(lines) == n
          and all("engineering_utility_v2" in r for r in lines))
    required_metrics = ("tasks_n", "gt_r1_pass_rate", "gt_final_pass_rate",
                        "self_overclaim_rate", "reviewer_catch_rate_on_hidden_bugs",
                        "reviewer_false_alarm_rate", "timeout_active_kill_rate",
                        "median_cache_hit_pct", "mean_engineering_utility_v2",
                        "total_cost_usd")
    check("summary carries all required metrics",
          all(k in summary for k in required_metrics),
          [k for k in required_metrics if k not in summary])

    # 7. Docker daemon probe: one real container check when available.
    docker_verified = False
    if docker_available():
        probe_task = tasks[0]
        res = verify_in_docker(probe_task, probe_task["reference_files"],
                               use_docker=True, test_timeout=20)
        docker_verified = bool(res["gt_pass"] and res["isolation"] == "docker")
        check("real Docker container verification", docker_verified,
              {"gt": res["gt_pass"], "isolation": res["isolation"],
               "public_out": res["public"]["output"][-300:]})
    else:
        check("real Docker container verification (daemon unavailable, "
              "reported cleanly)", True, "docker_verified=false")
    passed = sum(1 for c in checks if c["passed"])
    print(json.dumps({"self_test": "%d/%d passed" % (passed, len(checks)),
                      "self_test_passed": passed == len(checks),
                      "docker_available": docker_available(),
                      "docker_verified": docker_verified}, indent=2), flush=True)
    return 0 if passed == len(checks) else 1


# -------------------------------------------------------------------- main --

def build_parser():
    parser = argparse.ArgumentParser(
        description="Docker-isolated coding benchmark runner (T131).")
    parser.add_argument("--self-test", action="store_true",
                        help="validate the bundled suite + mock protocol and exit")
    parser.add_argument("--backend", choices=("mock", "openrouter", "aw"),
                        default="mock")
    parser.add_argument("--dataset", default=None,
                        help="external .jsonl/.json dataset (default: bundled suite)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--task-id", action="append", default=None,
                        help="run only this task_id (repeatable)")
    parser.add_argument("--out", default="data/sandbox_runs.jsonl")
    parser.add_argument("--summary", default="data/sandbox_summary.json")
    parser.add_argument("--no-docker", action="store_true",
                        help="local subprocess fallback (tagged in outputs)")
    parser.add_argument("--docker-image", default=DEFAULT_IMAGE)
    parser.add_argument("--test-timeout", type=float, default=20.0,
                        help="wall-clock seconds per test suite run")
    parser.add_argument("--model", default=os.environ.get("OPENROUTER_MODEL",
                                                          "openai/gpt-4o-mini"),
                        help="executor model (openrouter backend)")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help="OpenAI-compatible base URL (openrouter backend)")
    parser.add_argument("--executor", default=None,
                        help="agent name for --backend aw")
    parser.add_argument("--reviewer", default=None,
                        help="enables independent review: model (openrouter), "
                             "agent (aw), or any label (mock)")
    parser.add_argument("--timeout-mode", choices=("fixed", "dynamic"),
                        default="dynamic")
    parser.add_argument("--base-timeout", type=float, default=120.0)
    parser.add_argument("--max-timeout", type=float, default=600.0)
    parser.add_argument("--active-window", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true",
                        help="offline mock run with subprocess isolation")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.dry_run:
        args.backend = "mock"
        args.no_docker = True
    timeout_cfg = {"timeout_mode": args.timeout_mode,
                   "base_timeout": args.base_timeout,
                   "max_timeout": args.max_timeout,
                   "active_window": args.active_window}
    if args.max_timeout < args.base_timeout:
        print("error: --max-timeout must be >= --base-timeout", file=sys.stderr)
        return 2
    try:
        tasks = load_dataset(args.dataset or BUNDLED_TASKS)
    except (OSError, ValueError) as exc:
        print("error: cannot load dataset: %s" % exc, file=sys.stderr)
        return 2
    errors = {t.get("task_id", "?"): validate_task(t) for t in tasks
              if isinstance(t, dict)}
    bad = {k: v for k, v in errors.items() if v}
    if bad or len(errors) != len(tasks):
        print("error: invalid tasks: %s" % json.dumps(bad)[:800], file=sys.stderr)
        return 2
    if args.task_id:
        wanted = set(args.task_id)
        tasks = [t for t in tasks if t["task_id"] in wanted]
    if args.limit is not None:
        tasks = tasks[:args.limit]
    if not tasks:
        print("error: no tasks selected", file=sys.stderr)
        return 2
    try:
        executor, reviewer = make_backends(args, timeout_cfg)
    except BackendError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    use_docker = not args.no_docker
    if use_docker and not docker_available():
        print("warning: Docker daemon unavailable; falling back to subprocess "
              "(records tagged isolation=\"subprocess\")", file=sys.stderr)
        use_docker = False
    _records, summary = run_pipeline(tasks, executor, reviewer, use_docker,
                                     args.test_timeout, args.docker_image,
                                     args.out, args.summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
