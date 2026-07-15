#!/usr/bin/env python3
"""LLM-as-Judge: send traces to Claude for quality scoring."""

import json
import os
import re
import sys
import urllib.request
import urllib.error

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
if not ANTHROPIC_API_KEY:
    print("ANTHROPIC_API_KEY is not set — required for Claude-as-judge.")
    sys.exit(1)

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6")
ANTHROPIC_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")

RUBRIC = """You are evaluating a coding agent's performance in a multi-turn conversation about a software repository.

The agent was given tools (read files, run bash commands) and asked questions about a codebase.

Rate the agent's overall performance on these criteria (1-5 scale):

1. **tool_usage** — Did the agent use tools appropriately? Did it read relevant files and run sensible commands to answer the question? (5 = excellent tool selection, 1 = no tools used or irrelevant tool calls)
2. **accuracy** — Based on the tool results it received, did the agent provide correct and helpful answers? (5 = fully accurate, 1 = completely wrong)
3. **coherence** — Was the multi-turn conversation coherent? Did the agent maintain context and respond logically to follow-ups? (5 = perfectly coherent, 1 = incoherent/contradictory)

Return ONLY valid JSON in this format:
{"tool_usage": <1-5>, "accuracy": <1-5>, "coherence": <1-5>, "reasoning": "<brief explanation>"}"""


def extract_conversation(file_path):
    """Extract a readable conversation summary from a JSONL trace."""
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    parts = []

    for entry in lines:
        if entry.get("type") != "message":
            continue
        msg = entry["message"]

        if msg["role"] == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                text = "".join(p.get("text", "") for p in content)
            else:
                text = str(content)
            parts.append(f"USER: {text}")

        elif msg["role"] == "assistant":
            text_parts = []
            tool_parts = []
            content = msg.get("content", [])
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "text" and part.get("text"):
                        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", part["text"]).strip()
                        if cleaned:
                            text_parts.append(cleaned)
                    elif part.get("type") == "toolCall":
                        tool_parts.append(
                            f"[Tool call: {part.get('name')}({json.dumps(part.get('arguments', {}))})]"
                        )
            if tool_parts:
                parts.append(f"AGENT TOOLS: {', '.join(tool_parts)}")
            if text_parts:
                parts.append(f"AGENT: {chr(10).join(text_parts)}")

        elif msg["role"] == "toolResult":
            content = msg.get("content", "")
            if isinstance(content, list):
                result_text = "".join(p.get("text", "") for p in content)
            else:
                result_text = str(content)
            truncated = result_text[:500] + "..." if len(result_text) > 500 else result_text
            parts.append(f"[Tool result: {truncated}]")

    return "\n\n".join(parts)


def judge_trace(conversation):
    """Send a conversation to Claude and get quality scores."""
    body = json.dumps({
        "model": JUDGE_MODEL,
        "max_tokens": 500,
        "temperature": 0,
        "system": RUBRIC,
        "messages": [{"role": "user", "content": f"Here is the agent conversation to evaluate:\n\n{conversation}"}],
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{ANTHROPIC_BASE_URL}/v1/messages",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data.get("content", [{}])[0].get("text", "")
            match = re.search(r"\{[\s\S]*\}", text)
            if not match:
                print(f" ✗ (could not parse JSON)")
                return None
            return json.loads(match.group(0))
    except urllib.error.HTTPError as e:
        print(f" ✗ (HTTP {e.code}: {e.read().decode()[:200]})")
        return None
    except Exception as e:
        print(f" ✗ (error: {e})")
        return None


def judge_folder(folder_path):
    """Judge all traces in a folder."""
    scores = []

    for repo in sorted(os.listdir(folder_path)):
        repo_dir = os.path.join(folder_path, repo)
        if not os.path.isdir(repo_dir):
            continue

        for file in sorted(os.listdir(repo_dir)):
            if not file.endswith(".jsonl"):
                continue

            file_path = os.path.join(repo_dir, file)
            conversation = extract_conversation(file_path)
            print(f"  Judging {repo}/{file}...", end="", flush=True)
            score = judge_trace(conversation)
            if score:
                scores.append(score)
                print(f" ✓ ({score['tool_usage']}/{score['accuracy']}/{score['coherence']})")
            else:
                print()

    return scores


def average(scores, key):
    if not scores:
        return "N/A"
    return f"{sum(s[key] for s in scores) / len(scores):.1f}"


def main():
    if len(sys.argv) < 3:
        print("Usage: python src/judge.py <baseline-folder> <overdrive-folder>")
        print("Example: python src/judge.py dataset/sessions-baseline dataset/sessions")
        sys.exit(1)

    baseline_path, overdrive_path = sys.argv[1], sys.argv[2]

    print(f"\n=== LLM-as-Judge Evaluation ({JUDGE_MODEL}) ===\n")

    print("Judging BASELINE traces...")
    baseline_scores = judge_folder(baseline_path)

    print("\nJudging OVERDRIVE traces...")
    overdrive_scores = judge_folder(overdrive_path)

    print()
    print("╔═══════════════════════════════════════════════════════════╗")
    print("║         LLM-AS-JUDGE QUALITY SCORES (1-5)               ║")
    print("╠═══════════════════════════════════════════════════════════╣")
    print("║ Criterion        │  Baseline  │  Overdrive │   Delta    ║")
    print("╠──────────────────┼────────────┼────────────┼────────────╣")

    for criterion in ["tool_usage", "accuracy", "coherence"]:
        b = average(baseline_scores, criterion)
        o = average(overdrive_scores, criterion)
        if b != "N/A" and o != "N/A":
            delta = f"{float(o) - float(b):+.1f}"
        else:
            delta = "—"
        print(f"║ {criterion:<16} │ {b + '/5':>10} │ {o + '/5':>10} │ {delta:>10} ║")

    print("╚═══════════════════════════════════════════════════════════╝")
    print(f"\nSessions judged: {len(baseline_scores)} baseline, {len(overdrive_scores)} overdrive")


if __name__ == "__main__":
    main()
