"""Compare sampled token IDs, including acceptance, rollback and partial final cycles."""

import os
from pathlib import Path
import re
import subprocess
import sys


def run(model, mtp, confidence=0):
    prompts = [
        "Write a Python function to add two integers. Explain briefly.",
        "Review: " + "".join(
            f"def score_{j:05d}(items): return sum(x for x in items if x > {j%10}); "
            for j in range(201)
        ) + "Write a detailed code review and unit test suite.",
        "What is the capital of Austria? Answer in German.",
    ]
    exe = Path(__file__).resolve().parents[1] / "build" / "mistral5_run"
    env = dict(os.environ, NI_M5_IDS="1", NI_M5_MINP="1")
    env["NI_M5_MTP"] = str(mtp)
    env["NI_M5_CONFIDENCE"] = str(confidence)
    if mtp in ("tree", "tree-history") or (mtp and "NI_M5_RACE" in env):
        env["NI_M5_CHECK_STATE"] = "1"
    if mtp == 1 and "NI_M5_RACE" not in env:
        env["NI_M5_RANKS"] = "1"
    args = [exe, model, "128"]
    if mtp:
        args.append("--mtp")
    result = subprocess.run(args, env=env, input=("\n".join(prompts) + "\n").encode(),
                            capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-512:])
    if mtp:
        counts = re.findall(rb"accepted=(\d+) proposed=(\d+)", result.stderr)
        if len(counts) != len(prompts) or not any(0 < int(a) < int(n) for a, n in counts):
            raise AssertionError("did not exercise both acceptance and rejection")
    if mtp == 1 and "NI_M5_RACE" not in env:
        ranks = re.findall(rb"cycles=(\d+) first=(\d+) second=(\d+) third=(\d+)", result.stderr)
        if len(ranks) != len(prompts):
            raise AssertionError("missing rank diagnostics")
        for (n, a, b, c), (accepted, proposed) in zip(ranks, counts):
            if n != proposed or a != accepted or int(a) + int(b) + int(c) > int(n):
                raise AssertionError(f"invalid first-draft ranks {ranks} vs {counts}")
        print("Cycles and counts by draft rank (1, 2, 3)", [sum(map(int, col)) for col in zip(*ranks)])
    if mtp in ("tree", "tree-history"):
        branches = re.findall(rb"singles=(\d+) forks=(\d+),(\d+),(\d+)", result.stderr)
        totals = [sum(map(int, col)) for col in zip(*branches)]
        if len(branches) != len(prompts) or not all(totals) or not re.search(rb"triples=\d+,\d+,[1-9]", result.stderr):
            raise AssertionError(f"missing tree path {totals}")
        print("Single cycles and fork outcomes (miss, first, second)", totals)
    if mtp == 2:
        triples = re.findall(rb"triples=(\d+),(\d+),(\d+)", result.stderr)
        totals = [sum(map(int, column)) for column in zip(*triples)]
        if len(triples) != len(prompts) or not all(totals):
            raise AssertionError("missing rollback or full acceptance")
        if confidence and sum(int(n) for _, n in counts) - 2 * sum(totals) <= len(prompts):
            raise AssertionError("adaptive test did not reduce the depth")
        print("Three-row cycles by accepted drafts (0, 1, 2)", totals)
    ids = list(memoryview(result.stdout).cast("i"))
    if not ids or any(t < 0 or t >= 262144 for t in ids):
        raise AssertionError("invalid token stream")
    return ids


if __name__ == "__main__":
    baseline = run(sys.argv[1], 0)
    variants = [(1, 0), (2, 0), (2, 80), ("tree", 0), ("tree-history", 0)]
    if "NI_M5_RACE" in os.environ:
        variants.append((2, 90))
    for depth, threshold in variants:
        speculative = run(sys.argv[1], depth, threshold)
        if len(baseline) != len(speculative):
            raise AssertionError("different output lengths")
        for i, (left, right) in enumerate(zip(baseline, speculative)):
            if left != right:
                raise AssertionError(f"target sample differs at token {i}")
        print(f"MTP{depth} threshold={threshold} matched {len(baseline)} sampled token IDs")
