"""Copy lightweight cloud experiment reports into repo results/ and optionally git push."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

ALLOWLIST_FILENAMES = {
    "summary.json",
    "report.md",
    "comparison.md",
    "comparison_v2.md",
    "comparison_v3_full.md",
    "pareto_report.md",
    "pareto_summary.json",
    "pareto_chart.html",
    "bandit_router.json",
    "train_metrics.json",
    "sft_stats.json",
    "grpo_metrics.jsonl",
}


def copy_lightweight_results(src: str | Path, dst: str | Path) -> list[Path]:
    """Recursively copy only allowlisted lightweight metrics/report files."""
    src_path = Path(src).resolve()
    dst_path = Path(dst).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_path}")

    copied: list[Path] = []
    if src_path.is_file():
        if src_path.name in ALLOWLIST_FILENAMES:
            dst_path.mkdir(parents=True, exist_ok=True)
            target = dst_path / src_path.name
            shutil.copy2(src_path, target)
            copied.append(target)
        return copied

    for item in sorted(src_path.rglob("*")):
        if not item.is_file() or item.name not in ALLOWLIST_FILENAMES:
            continue
        rel = item.relative_to(src_path)
        target = dst_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        copied.append(target)
    return copied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync lightweight reports/metrics from Colab Drive into local/repo results/."
    )
    parser.add_argument("--src", required=True, help="Source directory (e.g. Drive eval_reports_16k).")
    parser.add_argument("--dst", default="results/latest", help="Destination directory inside repo.")
    parser.add_argument("--git-push", action="store_true", help="Commit and push copied files to origin main.")
    parser.add_argument("--commit-msg", default="", help="Optional commit message when using --git-push.")
    return parser.parse_args()


def _run_git_push(dst: Path, commit_msg: str) -> None:
    subprocess.run(["git", "add", str(dst)], check=True)
    status = subprocess.run(["git", "status", "--porcelain", "--", str(dst)], capture_output=True, text=True, check=True)
    if not status.stdout.strip():
        print("No new result changes to commit.")
        return
    msg = commit_msg or f"chore(results): publish cloud metrics to {dst}"
    user_name = subprocess.run(
        ["git", "config", "user.name"], capture_output=True, text=True
    ).stdout.strip()
    commit_cmd = ["git"]
    if not user_name:
        commit_cmd += [
            "-c",
            "user.name=colab-runner",
            "-c",
            "user.email=colab-runner@users.noreply.github.com",
        ]
    commit_cmd += ["commit", "-m", msg]
    subprocess.run(commit_cmd, check=True)

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        remote_url = subprocess.run(
            ["git", "remote", "get-url", "origin"], capture_output=True, text=True, check=True
        ).stdout.strip()
        if remote_url.startswith("https://github.com/"):
            auth_url = remote_url.replace("https://github.com/", f"https://x-access-token:{token}@github.com/", 1)
            res = subprocess.run(["git", "push", auth_url, "HEAD:main"], capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError("git push with GITHUB_TOKEN failed (stderr suppressed to protect token).")
            print("Pushed results to origin/main.")
            return
    subprocess.run(["git", "push", "origin", "HEAD:main"], check=True)
    print("Pushed results to origin/main.")


def main() -> None:
    args = parse_args()
    copied = copy_lightweight_results(args.src, args.dst)
    print(f"Copied {len(copied)} lightweight result file(s) -> {args.dst}")
    for path in copied:
        print(f"  - {path}")

    if args.git_push and copied:
        _run_git_push(Path(args.dst), args.commit_msg)


if __name__ == "__main__":
    main()
