#!/usr/bin/env python3
"""Automated evaluation: parse JSONL traces and compare baseline vs overdrive."""

import json
import os
import sys


def parse_trace(file_path):
    """Parse one JSONL trace file and return metrics."""
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    turns = 0
    tool_calls = 0
    valid_tool_calls = 0
    tool_call_errors = 0
    input_tokens = 0
    output_tokens = 0

    for entry in lines:
        if entry.get("type") != "message":
            continue
        msg = entry["message"]

        if msg["role"] == "assistant":
            turns += 1
            usage = msg.get("usage", {})
            input_tokens += usage.get("input", 0)
            output_tokens += usage.get("output", 0)

            content = msg.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "toolCall":
                        tool_calls += 1
                        if part.get("name") and part.get("arguments"):
                            valid_tool_calls += 1

        if msg["role"] == "toolResult" and msg.get("isError"):
            tool_call_errors += 1

    user_messages = sum(
        1 for e in lines
        if e.get("type") == "message" and e["message"]["role"] == "user"
    )
    completed = user_messages >= 4 and turns >= 5

    return {
        "turns": turns,
        "tool_calls": tool_calls,
        "valid_tool_calls": valid_tool_calls,
        "tool_call_errors": tool_call_errors,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "completed": completed,
    }


def analyze_folder(folder_path):
    """Analyze all traces in a folder and return aggregate stats."""
    stats = {
        "sessions": 0,
        "completed_sessions": 0,
        "total_turns": 0,
        "tool_calls": 0,
        "valid_tool_calls": 0,
        "tool_call_errors": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
    }

    for repo in os.listdir(folder_path):
        repo_dir = os.path.join(folder_path, repo)
        if not os.path.isdir(repo_dir):
            continue

        for file in os.listdir(repo_dir):
            if not file.endswith(".jsonl"):
                continue

            trace = parse_trace(os.path.join(repo_dir, file))
            stats["sessions"] += 1
            if trace["completed"]:
                stats["completed_sessions"] += 1
            stats["total_turns"] += trace["turns"]
            stats["tool_calls"] += trace["tool_calls"]
            stats["valid_tool_calls"] += trace["valid_tool_calls"]
            stats["tool_call_errors"] += trace["tool_call_errors"]
            stats["total_input_tokens"] += trace["input_tokens"]
            stats["total_output_tokens"] += trace["output_tokens"]

    stats["avg_output_tokens_per_turn"] = (
        round(stats["total_output_tokens"] / stats["total_turns"])
        if stats["total_turns"] > 0
        else 0
    )

    return stats


def pct(n, d):
    return f"{round(n / d * 100)}%" if d > 0 else "N/A"


def print_comparison(baseline_path, overdrive_path):
    """Print side-by-side comparison table."""
    baseline = analyze_folder(baseline_path)
    overdrive = analyze_folder(overdrive_path)

    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║           AGENTIC QUALITY EVALUATION — COMPARISON              ║")
    print("╠══════════════════════════════════════════════════════════════════╣")
    print("║ Metric                      │  Baseline  │  Overdrive │  Delta  ║")
    print("╠─────────────────────────────┼────────────┼────────────┼─────────╣")

    def row(label, b, o, delta=""):
        print(f"║ {label:<27} │ {str(b):>10} │ {str(o):>10} │ {str(delta):>7} ║")

    row("Sessions", baseline["sessions"], overdrive["sessions"])
    row(
        "Completed (all 5 turns)",
        f"{baseline['completed_sessions']}/{baseline['sessions']}",
        f"{overdrive['completed_sessions']}/{overdrive['sessions']}",
    )
    row("Total agent turns", baseline["total_turns"], overdrive["total_turns"])
    row("Tool calls made", baseline["tool_calls"], overdrive["tool_calls"])
    row(
        "Valid tool calls",
        pct(baseline["valid_tool_calls"], baseline["tool_calls"]),
        pct(overdrive["valid_tool_calls"], overdrive["tool_calls"]),
    )
    row("Tool call errors", baseline["tool_call_errors"], overdrive["tool_call_errors"])
    row(
        "Avg output tokens/turn",
        baseline["avg_output_tokens_per_turn"],
        overdrive["avg_output_tokens_per_turn"],
    )
    row(
        "Total input tokens",
        f"{baseline['total_input_tokens']:,}",
        f"{overdrive['total_input_tokens']:,}",
    )
    row(
        "Total output tokens",
        f"{baseline['total_output_tokens']:,}",
        f"{overdrive['total_output_tokens']:,}",
    )

    print("╚══════════════════════════════════════════════════════════════════╝")

    baseline_valid_rate = (
        baseline["valid_tool_calls"] / baseline["tool_calls"]
        if baseline["tool_calls"] > 0
        else 1
    )
    overdrive_valid_rate = (
        overdrive["valid_tool_calls"] / overdrive["tool_calls"]
        if overdrive["tool_calls"] > 0
        else 1
    )

    baseline_completion_rate = (
        baseline["completed_sessions"] / baseline["sessions"]
        if baseline["sessions"] > 0
        else 1
    )
    overdrive_completion_rate = (
        overdrive["completed_sessions"] / overdrive["sessions"]
        if overdrive["sessions"] > 0
        else 1
    )

    degraded = (
        overdrive_completion_rate < baseline_completion_rate * 0.9
        or overdrive_valid_rate < baseline_valid_rate * 0.9
    )

    if degraded:
        print("\n⚠️  WARNING: Overdrive config shows potential quality degradation.")
    else:
        print("\n✓ No quality degradation detected. Overdrive config is functionally equivalent.")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python src/evaluate.py <baseline-folder> <overdrive-folder>")
        print("Example: python src/evaluate.py dataset/sessions-baseline dataset/sessions")
        sys.exit(1)

    print_comparison(sys.argv[1], sys.argv[2])
