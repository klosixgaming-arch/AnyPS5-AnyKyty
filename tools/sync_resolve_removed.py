import argparse
import fnmatch
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

RULES = ".github/sync-removed-paths.txt"
FRAGMENTS = "docs/dev/debt/changes/"
DEBT_FOLD = "tools/debt_fold.py"
RESOLVE_OURS = ".github/sync-keep-ours-paths.txt"
RM_BATCH_SIZE = 200
FRAGMENT_PATH = re.compile(r"docs/dev/debt/changes/[^\s:]+\.md")


def git(*args, check=True, text=True, stdin=None):
    result = subprocess.run(["git", *args], capture_output=True, text=text, input=stdin)
    if check and result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def load_rules(path):
    rules = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rules.append(line)
    return rules


def matches(rules, path):
    for rule in rules:
        if rule.endswith("/"):
            if path.startswith(rule):
                return True
        elif any(char in rule for char in "*?["):
            if fnmatch.fnmatchcase(path, rule):
                return True
        elif path == rule:
            return True
    return False


def head_files():
    return set(git("ls-tree", "-r", "--name-only", "-z", "HEAD").stdout.split("\0"))


def unmerged_entries():
    entries = {}
    for entry in git("ls-files", "-u", "-z").stdout.split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        _, sha, stage_text = meta.split()
        stage = int(stage_text)
        record = entries.setdefault(path, {"stages": set(), "theirs_sha": None})
        record["stages"].add(stage)
        if stage == 3:
            record["theirs_sha"] = sha
    return entries


def unmerged():
    return {path: info["stages"] for path, info in unmerged_entries().items()}


def merge_head_tree():
    if git("rev-parse", "--verify", "-q", "MERGE_HEAD", check=False).returncode != 0:
        return {}, {}
    by_path = {}
    by_sha = {}
    for entry in git("ls-tree", "-r", "-z", "MERGE_HEAD").stdout.split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        _, kind, sha = meta.split()
        if kind == "blob":
            by_path[path] = sha
            by_sha.setdefault(sha, []).append(path)
    return by_path, by_sha


def staged_additions():
    names = git("diff", "--cached", "--name-only", "--diff-filter=A", "-z", "HEAD").stdout.split("\0")
    return [name for name in names if name]


def remove(paths):
    for offset in range(0, len(paths), RM_BATCH_SIZE):
        git("rm", "-q", "-f", "--", *paths[offset:offset + RM_BATCH_SIZE])


def relocated_removed_source(path, info, present, rules, by_path, by_sha):
    if path in present or info["stages"] != {3} or not info["theirs_sha"]:
        return None
    if path in by_path:
        return None
    name = Path(path).name
    for source in by_sha.get(info["theirs_sha"], ()):
        if Path(source).name == name and matches(rules, source):
            return source
    return None


def resolve_removed(rules):
    present = head_files()
    entries = unmerged_entries()
    by_path, by_sha = merge_head_tree()
    removed = []
    relocated = []
    for path, info in sorted(entries.items()):
        if path in present:
            continue
        if matches(rules, path):
            if 2 not in info["stages"]:
                removed.append(path)
        elif relocated_removed_source(path, info, present, rules, by_path, by_sha):
            relocated.append(path)
    remove(removed)
    remove(relocated)
    added = [path for path in staged_additions() if path not in present and matches(rules, path)]
    remove(added)
    return removed, added + relocated


def keep_ours(rules):
    resolved = []
    stages = unmerged()
    for path in sorted(stages):
        if not matches(rules, path) or not {1, 2, 3} <= stages[path]:
            continue
        base, ours, theirs = (git("show", f":{stage}:{path}", text=False).stdout for stage in (1, 2, 3))
        with tempfile.TemporaryDirectory(prefix="anyps5-sync-keep-ours-") as directory:
            folder = Path(directory)
            for name, data in (("base", base), ("ours", ours), ("theirs", theirs)):
                (folder / name).write_bytes(data)
            subprocess.run(["git", "merge-file", "--ours", str(folder / "ours"), str(folder / "base"), str(folder / "theirs")],
                           capture_output=True)
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((folder / "ours").read_bytes())
        git("add", "--", path)
        resolved.append(path)
    return resolved


def _prepare_prune_check_root(unmerged_debt, unmerged_tools):
    temp_dir = tempfile.TemporaryDirectory(prefix="anyps5-sync-prune-")
    root = Path(temp_dir.name)
    if unmerged_debt:
        debt_tree = Path("docs/dev/debt")
        if debt_tree.is_dir():
            shutil.copytree(debt_tree, root / "docs" / "dev" / "debt")
        for doc_path in ("docs/dev/debt.md", "docs/dev/TechnicalDebt.md"):
            doc = Path(doc_path)
            if doc.is_file():
                (root / doc_path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(doc, root / doc_path)
        for path in unmerged_debt:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git("show", f":2:{path}", text=False).stdout)
    if unmerged_tools:
        tools_dir = root / "tools"
        tools_dir.mkdir(parents=True, exist_ok=True)
        for script in Path("tools").glob("*.py"):
            shutil.copy2(script, tools_dir / script.name)
        for path in unmerged_tools:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git("show", f":2:{path}", text=False).stdout)
    return temp_dir, root


def prune_fragments(present):
    removed = []
    deleted_fragments = [
        path for path, stages in sorted(unmerged().items())
        if path.startswith(FRAGMENTS) and path.endswith(".md") and path not in present and 2 not in stages
    ]
    if deleted_fragments:
        remove(deleted_fragments)
        removed.extend(deleted_fragments)
    current_unmerged = unmerged()
    unmerged_debt = [
        path for path, stages in sorted(current_unmerged.items())
        if (path in ("docs/dev/debt.md", "docs/dev/TechnicalDebt.md") or path.startswith("docs/dev/debt/"))
        and path in present and 2 in stages
    ]
    unmerged_tools = [
        path for path, stages in sorted(current_unmerged.items())
        if path.startswith("tools/") and path.count("/") == 1 and path.endswith(".py")
        and path in present and 2 in stages
    ]
    temp_dir, check_root = _prepare_prune_check_root(unmerged_debt, unmerged_tools) if (unmerged_debt or unmerged_tools) else (None, None)
    try:
        limit = max(1000, len(list(Path(FRAGMENTS).glob("*.md"))) + 1) if Path(FRAGMENTS).is_dir() else 1
        debt_fold_script = str(check_root / DEBT_FOLD) if unmerged_tools else DEBT_FOLD
        cmd = [sys.executable, "-I", debt_fold_script, "--check"]
        if unmerged_debt:
            cmd.extend(["--root", str(check_root)])
        elif unmerged_tools:
            cmd.extend(["--root", str(Path.cwd())])
        for _ in range(limit):
            result = subprocess.run(cmd, capture_output=True, text=True)
            findings = result.stdout + result.stderr
            targets = sorted({
                match.group(0)
                for match in FRAGMENT_PATH.finditer(findings)
                if match.group(0) not in present and Path(match.group(0)).is_file()
            })
            if not targets:
                if result.returncode != 0 and "Traceback (most recent call last):" in findings:
                    raise RuntimeError(f"{DEBT_FOLD} failed while pruning fragments:\n{findings.strip()}")
                break
            remove(targets)
            if unmerged_debt:
                for path in targets:
                    (check_root / path).unlink(missing_ok=True)
            removed.extend(targets)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()
    return removed


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="finish a merge of upstream by keeping the deletion of the paths this fork removed")
    parser.add_argument("--rules", default=RULES, help="removed paths, one per line (default: %(default)s)")
    parser.add_argument("--keep-ours", default=RESOLVE_OURS,
                        help="files whose conflicting hunks only concern removed code, resolved to our side (default: %(default)s)")
    parser.add_argument("--prune-fragments", action="store_true",
                        help="also remove debt fragments added by the merge that no longer apply")
    args = parser.parse_args(argv)
    rules = load_rules(args.rules)
    removed, added = resolve_removed(rules)
    ours = keep_ours(load_rules(args.keep_ours)) if Path(args.keep_ours).is_file() else []
    pruned = prune_fragments(head_files()) if args.prune_fragments else []
    for label, paths in (("deleted by us, modified by upstream: kept deleted", removed),
                         ("added by upstream under a removed path: dropped", added),
                         ("conflicting hunks resolved to our side", ours),
                         ("debt fragments that no longer apply: dropped", pruned)):
        for path in paths:
            print(f"{label}: {path}")
    remaining = sorted(unmerged())
    for path in remaining:
        print(f"conflict: {path}")
    return 1 if remaining else 0


if __name__ == "__main__":
    sys.exit(main())
