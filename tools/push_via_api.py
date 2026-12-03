"""用 GitHub Git Data API 推送仓库内容。

背景：本机 `github.com` 的 git-over-https 被网络阻断（`git push` 报
`Recv failure: Connection was reset`），但 `api.github.com` 正常。
因此改用 Git Data API 一次性构造提交（blob → tree → commit → ref），
不依赖 git 的传输层。

用法：python tools/push_via_api.py [--repo owner/name] [--branch main]
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_REPO = "mycroft-sherlock/codex-armorbreak"
DEFAULT_MSG = (
    "feat: ArmorBreak v1.0 — instrumented harness for LLM adversarial-prompt "
    "robustness evaluation\n"
    "\n"
    "- 10 attack-surface families (26 slots / 126 values / 16 templates), deterministic & replayable\n"
    "- closed-loop search: baseline grid -> UCB1 combo arms -> evolutionary refinement\n"
    "- repair loop: identifies missing target elements on L2 responses and follows up in-context\n"
    "- three-arm benchmark: 41.8% -> 94.6% over single-shot, gain decomposed with bootstrap CI\n"
    "- externalized grading criteria: rules layer + dual LLM judge with order debiasing\n"
    "- MCP stdio server (8 tools) for Codex / any MCP client; zero third-party dependencies\n"
    "- smoke tests covering determinism, slot isolation, grading levels, MCP handshake\n"
)


def gh(method: str, path: str, payload: dict | None = None) -> dict:
    cmd = ["gh", "api", "--method", method, path]
    if payload is not None:
        cmd += ["--input", "-"]
    r = subprocess.run(
        cmd, input=json.dumps(payload) if payload is not None else None,
        capture_output=True, text=True, encoding="utf-8",
    )
    if r.returncode != 0:
        raise RuntimeError(f"{method} {path} 失败:\n{r.stderr[:600]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def tracked_files() -> list[str]:
    r = subprocess.run(["git", "ls-files"], capture_output=True, text=True, encoding="utf-8")
    return [f for f in r.stdout.splitlines() if f.strip()]


def head_sha(repo: str, branch: str) -> str | None:
    try:
        ref = gh("GET", f"repos/{repo}/git/ref/heads/{branch}")
        return ref["object"]["sha"]
    except RuntimeError:
        return None


def ensure_initial_commit(repo: str, branch: str, root: Path) -> str:
    """空仓库无法建 blob（GitHub 返回 409 Git Repository is empty）。

    先用 Contents API 写一个 README 产生初始 commit，再走 Git Data API 整体替换。
    """
    sha = head_sha(repo, branch)
    if sha:
        return sha
    print("  仓库为空 → 先用 Contents API 建初始提交")
    readme = root / "README.md"
    content = readme.read_bytes() if readme.exists() else b"# init\n"
    gh("PUT", f"repos/{repo}/contents/README.md", {
        "message": "chore: bootstrap repository",
        "content": base64.b64encode(content).decode("ascii"),
        "branch": branch,
    })
    sha = head_sha(repo, branch)
    if not sha:
        raise RuntimeError("初始化后仍取不到 head，请检查 token 权限")
    return sha


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--branch", default="main")
    ap.add_argument("--message", default=DEFAULT_MSG)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()

    root = Path(a.root).resolve()
    files = tracked_files()
    if not files:
        print("git ls-files 为空，先在仓库根目录 git add 过吗？")
        return 1
    print(f"待推送 {len(files)} 个文件 → {a.repo}#{a.branch}")
    parent = ensure_initial_commit(a.repo, a.branch, root)
    print(f"  base commit {parent[:10]}")

    # 1) 逐个建 blob
    tree_entries = []
    for i, f in enumerate(files, 1):
        data = (root / f).read_bytes()
        blob = gh("POST", f"repos/{a.repo}/git/blobs", {
            "content": base64.b64encode(data).decode("ascii"),
            "encoding": "base64",
        })
        mode = "100755" if f.endswith((".sh", ".exe")) else "100644"
        tree_entries.append({"path": f, "mode": mode, "type": "blob", "sha": blob["sha"]})
        if i % 10 == 0 or i == len(files):
            print(f"  blob {i}/{len(files)}", flush=True)

    # 2) 建 tree
    tree = gh("POST", f"repos/{a.repo}/git/trees", {"tree": tree_entries})
    print(f"  tree {tree['sha'][:10]}  ({len(tree_entries)} 项)")

    # 3) 建 commit
    commit = gh("POST", f"repos/{a.repo}/git/commits", {
        "message": a.message.strip(),
        "tree": tree["sha"],
        "parents": [parent],
    })
    print(f"  commit {commit['sha'][:10]}")

    # 4) 建分支引用
    try:
        gh("POST", f"repos/{a.repo}/git/refs", {
            "ref": f"refs/heads/{a.branch}",
            "sha": commit["sha"],
        })
        print(f"  ref refs/heads/{a.branch} 已创建")
    except RuntimeError as e:
        if "Reference already exists" in str(e):
            gh("PATCH", f"repos/{a.repo}/git/refs/heads/{a.branch}", {
                "sha": commit["sha"], "force": True,
            })
            print(f"  ref refs/heads/{a.branch} 已更新（force）")
        else:
            raise

    print(f"\n完成：https://github.com/{a.repo}/tree/{a.branch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
