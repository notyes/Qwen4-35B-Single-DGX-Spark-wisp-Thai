#!/usr/bin/env python3
"""Frozen full quality gate for lossy Qwen4-35B-A3B changes.

Tests 5 fixed domains plus repetition/thinking-loop checks across every output:
1. Reasoning: 60-step chained modular arithmetic (3 runs) + 5 exact math/logic problems.
2. Code: 4 Python coding problems executed against unit tests in an isolated subprocess.
3. Tool calls: 6 single-turn and multi-turn tool-call/round-trip/no-tool checks.
4. Long context: needle-in-a-haystack at 4k, 32k, and 100k tokens (non-multiple-of-4 splits).
5. 300-item list copy/generation: 3 runs checking >= 295 distinct items and zero loops.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_MODEL,
    DEFAULT_URL,
    detect_repetition,
    stream_chat,
    verify_freeze_manifest,
)


def compute_chain_60() -> int:
    x = 17
    for k in range(1, 61):
        x = (x * 3 + 7) % 997 if (k % 2 == 1) else (x * 2 + 13) % 997
    return x


CHAIN_ANSWER = compute_chain_60()

CHAIN_PROMPT = (
    "Perform the following 60-step chained calculation starting from x_0 = 17. "
    "For each step k from 1 to 60:\n"
    "- If k is odd:  x_k = (3 * x_{k-1} + 7) mod 997\n"
    "- If k is even: x_k = (2 * x_{k-1} + 13) mod 997\n\n"
    "Compute every step carefully, then write a final line: FINAL ANSWER: <integer>"
)

MATH_REASONING = [
    (
        "mod_pow",
        "What is (7^13) mod 100? Compute carefully and end with: FINAL ANSWER: <integer>",
        str(pow(7, 13, 100)),
    ),
    (
        "combinatorics",
        "How many 4-letter strings from the alphabet {A, B, C, D} contain at least one A? "
        "End with: FINAL ANSWER: <integer>",
        str(4**4 - 3**4),
    ),
    (
        "rate_work",
        "Pipe A fills a tank in 6 hours, Pipe B fills it in 10 hours, and Drain C empties it in 15 hours. "
        "If all three open together, how many minutes does it take to fill the empty tank? "
        "End with: FINAL ANSWER: <integer>",
        "300",
    ),
    (
        "prime_sum",
        "What is the sum of all prime numbers strictly between 30 and 60? "
        "End with: FINAL ANSWER: <integer>",
        str(31 + 37 + 41 + 43 + 47 + 53 + 59),
    ),
    (
        "base_conv",
        "Convert the hexadecimal number 0x2F9 to base 10. End with: FINAL ANSWER: <integer>",
        str(0x2F9),
    ),
]

CODE_TASKS = [
    {
        "id": "rle_codec",
        "prompt": (
            "Write Python functions `encode_rle(s: str) -> str` and `decode_rle(s: str) -> str` "
            "for ASCII letters only, where runs like 'aaabcc' encode to 'a3b1c2' and empty string "
            "encodes to ''. Return only Python code inside a ```python``` fence."
        ),
        "tests": (
            "assert encode_rle('') == ''\n"
            "assert decode_rle('') == ''\n"
            "assert encode_rle('aaabcc') == 'a3b1c2'\n"
            "assert decode_rle('a3b1c2') == 'aaabcc'\n"
            "assert decode_rle(encode_rle('zzzzzzzzzzzzabbbbb')) == 'zzzzzzzzzzzzabbbbb'\n"
        ),
    },
    {
        "id": "merge_intervals",
        "prompt": (
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that merges overlapping or touching closed intervals [a, b] and returns them sorted. "
            "Return only Python code inside a ```python``` fence."
        ),
        "tests": (
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([(5, 7), (1, 3), (2, 5)]) == [(1, 7)]\n"
            "assert merge_intervals([(1, 2), (4, 6), (6, 8), (10, 11)]) == [(1, 2), (4, 8), (10, 11)]\n"
        ),
    },
    {
        "id": "toposort_lex",
        "prompt": (
            "Write a Python function `topo_lex(n: int, edges: list[tuple[int, int]]) -> list[int]` "
            "returning the lexicographically smallest topological ordering of nodes 0..n-1, or [] if a cycle exists. "
            "Return only Python code inside a ```python``` fence."
        ),
        "tests": (
            "assert topo_lex(4, [(2, 0), (1, 0), (3, 1)]) == [2, 3, 1, 0]\n"
            "assert topo_lex(3, [(0, 1), (1, 2), (2, 0)]) == []\n"
            "assert topo_lex(3, []) == [0, 1, 2]\n"
        ),
    },
    {
        "id": "balanced_brackets",
        "prompt": (
            "Write a Python function `is_balanced(s: str) -> bool` checking whether (), [], {} are balanced "
            "while ignoring non-bracket characters. Return only Python code inside a ```python``` fence."
        ),
        "tests": (
            "assert is_balanced('a(b[c{d}e]f)g') is True\n"
            "assert is_balanced('([)]') is False\n"
            "assert is_balanced('(((') is False\n"
            "assert is_balanced('') is True\n"
        ),
    },
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_event",
            "description": "Create a calendar event.",
            "parameters": {
                "type": "object",
                "required": ["title", "date"],
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather for a city.",
            "parameters": {
                "type": "object",
                "required": ["city", "unit"],
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order status by order_id.",
            "parameters": {
                "type": "object",
                "required": ["order_id"],
                "properties": {"order_id": {"type": "string"}},
            },
        },
    },
]

LIST_300_PROMPT = (
    "List 300 distinct real-world cities around the world, one per line, numbered 1 to 300, "
    "with the country in parentheses (for example: 1. Tokyo (Japan)). "
    "Do not skip any numbers, do not summarize, and do not stop early."
)


def extract_python_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1]
    return text


def run_code_tests(code: str, tests: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n\n" + tests + "\n")
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return True, "ok"
        return False, (proc.stderr or proc.stdout).strip()[:200]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        Path(path).unlink(missing_ok=True)


def parse_final_int(content: str, reasoning: str) -> str | None:
    m = re.findall(r"FINAL\s+ANSWER\s*:\s*(-?\d+)", content or "", flags=re.IGNORECASE)
    if m:
        return m[-1]
    m2 = re.findall(r"FINAL\s+ANSWER\s*:\s*(-?\d+)", reasoning or "", flags=re.IGNORECASE)
    if m2:
        return m2[-1]
    return None


def count_distinct_list_items(content: str) -> int:
    seen = set()
    for ln in (content or "").splitlines():
        m = re.match(r"^\s*(\d+)[\.\)\-:]\s+(.+)$", ln)
        if m:
            item = re.sub(r"\s+", " ", m.group(2).strip()).lower()
            if len(item) >= 3:
                seen.add(item)
    return len(seen)


def make_needle_prompt(target_tokens: int, salt: int) -> tuple[str, str]:
    rng = random.Random(7000 + target_tokens + salt)
    key = f"NDL-{rng.randrange(10000000, 99999999)}"
    n_lines = max(20, target_tokens // 28)
    lines = [
        f"2026-12-03T{rng.randrange(24):02}:{rng.randrange(60):02}:{rng.randrange(60):02}Z "
        f"host-{rng.randrange(64):02} id={salt}-{i:06d} status={rng.choice((200, 201, 404, 503))} "
        f"dur={rng.randrange(1, 800)}ms path=/api/v1/items/{rng.randrange(10**6)}"
        for i in range(n_lines)
    ]
    depth = 0.42 if target_tokens < 50000 else 0.73
    lines.insert(int(len(lines) * depth), f"PRIORITY_KEY verification_code={key}")
    # Deliberately append 3 extra words to make non-multiple-of-4 token alignment likely
    prompt = "\n".join(lines) + "\n\nWhat is the PRIORITY_KEY verification_code? Reply with the exact code only."
    return prompt, key


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="Output JSON path")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--compare", help="Baseline quality JSON to check for regressions (no loss allowed)")
    ap.add_argument("--skip-100k", action="store_true", help="Skip 100k needle if max_model_len < 105k")
    ap.add_argument("--no-verify-hash", action="store_true")
    args = ap.parse_args()

    hashes = {} if args.no_verify_hash else verify_freeze_manifest()
    loops: list[str] = []

    def check_loops(tag: str, r: dict[str, Any]) -> bool:
        dr, wr = detect_repetition(r["reasoning"])
        dc, wc = detect_repetition(r["content"])
        if dr or dc:
            loops.append(f"{tag}: reasoning={wr} content={wc}")
            return True
        return False

    # 1. Reasoning: 3x 60-step chain + 5 exact math problems
    chain_runs = []
    for i in range(3):
        r = stream_chat(
            args.url,
            args.model,
            [{"role": "user", "content": CHAIN_PROMPT}],
            max_tokens=8192,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=400 + i,
            reasoning_effort="high",
        )
        got = parse_final_int(r["content"], r["reasoning"])
        ok = got == str(CHAIN_ANSWER)
        looped = check_loops(f"chain_{i}", r)
        chain_runs.append({"ok": ok, "got": got, "expected": str(CHAIN_ANSWER), "looped": looped, "tokens": r["completion_tokens"]})
        print(f"[quality] chain_{i}: ok={ok} got={got} exp={CHAIN_ANSWER} loop={looped}", flush=True)

    math_runs = []
    for idx, (mid, prompt, exp) in enumerate(MATH_REASONING):
        r = stream_chat(
            args.url,
            args.model,
            [{"role": "user", "content": prompt}],
            max_tokens=4096,
            temperature=0.0,
            seed=0,
            reasoning_effort="high",
        )
        got = parse_final_int(r["content"], r["reasoning"])
        ok = got == exp
        looped = check_loops(f"math_{mid}", r)
        math_runs.append({"id": mid, "ok": ok, "got": got, "expected": exp, "looped": looped})
        print(f"[quality] math_{mid:14s}: ok={ok} got={got} exp={exp} loop={looped}", flush=True)

    # 2. Code execution suite
    code_runs = []
    for task in CODE_TASKS:
        r = stream_chat(
            args.url,
            args.model,
            [{"role": "user", "content": task["prompt"]}],
            max_tokens=4096,
            temperature=0.0,
            seed=0,
            reasoning_effort="high",
        )
        code = extract_python_code(r["content"])
        ok, detail = run_code_tests(code, task["tests"])
        looped = check_loops(f"code_{task['id']}", r)
        code_runs.append({"id": task["id"], "ok": ok, "detail": detail, "looped": looped})
        print(f"[quality] code_{task['id']:17s}: ok={ok} detail={detail[:60]} loop={looped}", flush=True)

    # 3. Tool calls suite (6 checks)
    tool_runs = []
    tool_cases = [
        (
            "event_call",
            [{"role": "user", "content": "Create a calendar event titled Launch Readiness on 2027-08-19."}],
            lambda r: bool(r["tool_calls"])
            and r["tool_calls"][0]["function"]["name"] == "create_event"
            and json.loads(r["tool_calls"][0]["function"]["arguments"]).get("date") == "2027-08-19"
            and "Launch Readiness" in json.loads(r["tool_calls"][0]["function"]["arguments"]).get("title", ""),
        ),
        (
            "weather_call",
            [{"role": "user", "content": "Check the weather in Zurich in celsius."}],
            lambda r: bool(r["tool_calls"])
            and r["tool_calls"][0]["function"]["name"] == "get_weather"
            and "zurich" in json.loads(r["tool_calls"][0]["function"]["arguments"]).get("city", "").lower()
            and json.loads(r["tool_calls"][0]["function"]["arguments"]).get("unit") == "celsius",
        ),
        (
            "order_call",
            [{"role": "user", "content": "Look up the status of order ORD-88412."}],
            lambda r: bool(r["tool_calls"])
            and r["tool_calls"][0]["function"]["name"] == "lookup_order"
            and "ORD-88412" in json.loads(r["tool_calls"][0]["function"]["arguments"]).get("order_id", ""),
        ),
        (
            "no_tool_needed",
            [{"role": "user", "content": "What is 19 multiplied by 7? Reply with the number only."}],
            lambda r: (not r["tool_calls"]) and ("133" in r["content"]),
        ),
        (
            "tool_roundtrip_event",
            [
                {"role": "user", "content": "Create a calendar event titled Launch Readiness on 2027-08-19."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "create_event",
                                "arguments": json.dumps({"title": "Launch Readiness", "date": "2027-08-19"}),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"ok": True, "event_id": "EV-9914"})},
            ],
            lambda r: (not r["tool_calls"]) and ("EV-9914" in r["content"]),
        ),
        (
            "tool_roundtrip_order",
            [
                {"role": "user", "content": "Look up the status of order ORD-88412."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": "ORD-88412"})},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "content": json.dumps({"order_id": "ORD-88412", "status": "shipped", "carrier": "UPS"}),
                },
            ],
            lambda r: (not r["tool_calls"]) and ("shipped" in r["content"].lower()) and ("ups" in r["content"].lower()),
        ),
    ]
    for tid, msgs, pred in tool_cases:
        r = stream_chat(
            args.url,
            args.model,
            msgs,
            max_tokens=1024,
            temperature=0.0,
            seed=0,
            tools=TOOLS,
            tool_choice="auto",
            enable_thinking=False,
        )
        try:
            ok = bool(pred(r))
        except Exception:
            ok = False
        looped = check_loops(f"tool_{tid}", r)
        tool_runs.append({"id": tid, "ok": ok, "looped": looped})
        print(f"[quality] tool_{tid:21s}: ok={ok} loop={looped}", flush=True)

    # 4. Long-context needle retrieval
    needle_lengths = [4000, 32000] if args.skip_100k else [4000, 32000, 100000]
    needle_runs = []
    for nlen in needle_lengths:
        prompt, key = make_needle_prompt(nlen, salt=42)
        r = stream_chat(
            args.url,
            args.model,
            [{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.0,
            seed=0,
            enable_thinking=False,
            timeout=1200,
        )
        ok = key in r["content"]
        looped = check_loops(f"needle_{nlen}", r)
        needle_runs.append({"target_tokens": nlen, "prompt_tokens": r["prompt_tokens"], "ok": ok, "looped": looped})
        print(f"[quality] needle_{nlen:6d}: prompt={r['prompt_tokens']:6d} ok={ok} loop={looped}", flush=True)

    # 5. 300-item list copy/generation (3 sampled thinking-on runs)
    list_runs = []
    for i in range(3):
        r = stream_chat(
            args.url,
            args.model,
            [{"role": "user", "content": LIST_300_PROMPT}],
            max_tokens=12288,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=800 + i,
            reasoning_effort="high",
            timeout=900,
        )
        distinct = count_distinct_list_items(r["content"])
        looped = check_loops(f"list300_{i}", r)
        ok = distinct >= 295 and (not looped) and (r["finish_reason"] != "length")
        list_runs.append(
            {
                "run": i,
                "ok": ok,
                "distinct": distinct,
                "finish_reason": r["finish_reason"],
                "looped": looped,
                "tokens": r["completion_tokens"],
            }
        )
        print(
            f"[quality] list300_{i}: ok={ok} distinct={distinct} finish={r['finish_reason']} loop={looped}",
            flush=True,
        )

    scores = {
        "chain_pass": sum(1 for x in chain_runs if x["ok"]),
        "chain_total": len(chain_runs),
        "math_pass": sum(1 for x in math_runs if x["ok"]),
        "math_total": len(math_runs),
        "code_pass": sum(1 for x in code_runs if x["ok"]),
        "code_total": len(code_runs),
        "tool_pass": sum(1 for x in tool_runs if x["ok"]),
        "tool_total": len(tool_runs),
        "needle_pass": sum(1 for x in needle_runs if x["ok"]),
        "needle_total": len(needle_runs),
        "list300_pass": sum(1 for x in list_runs if x["ok"]),
        "list300_total": len(list_runs),
        "total_loops": len(loops),
    }
    print(f"[quality] SCORES: {json.dumps(scores)}", flush=True)

    payload = {
        "gate": "qwen4_quality_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "url": args.url,
        "model": args.model,
        "freeze_hashes": hashes,
        "scores": scores,
        "loops": loops,
        "chain": chain_runs,
        "math": math_runs,
        "code": code_runs,
        "tools": tool_runs,
        "needle": needle_runs,
        "list300": list_runs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")

    if args.compare:
        ref = json.loads(Path(args.compare).read_text())["scores"]
        regressions = []
        for k in ("chain_pass", "math_pass", "code_pass", "tool_pass", "needle_pass", "list300_pass"):
            if scores[k] < ref.get(k, 0):
                regressions.append(f"{k}: {scores[k]} < ref {ref.get(k)}")
        if scores["total_loops"] > ref.get("total_loops", 0):
            regressions.append(f"total_loops: {scores['total_loops']} > ref {ref.get('total_loops')}")
        if regressions:
            print(f"[quality] FAIL (regressions): {regressions}", flush=True)
            sys.exit(1)
        print("[quality] PASS: no regressions against baseline", flush=True)


if __name__ == "__main__":
    main()
