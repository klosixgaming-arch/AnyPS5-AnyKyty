import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "sync_resolve_removed.py"
RULES = "# removed with the driver\nlegacy/\nlib/Old.cpp\n"
KEEP = "docs/ENV.md\n"
LINES = "".join(f"line {number}\n" for number in range(1, 41))


def git(root, *args, check=True):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                          cwd=root, capture_output=True, text=True, check=check)


def write(root, path, text):
    target = Path(root, path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def commit(root, message):
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)


class SyncResolveRemovedTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="anyps5-sync-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        git(self.root, "init", "-q", "-b", "main")
        write(self.root, ".github/sync-removed-paths.txt", RULES)
        write(self.root, ".github/sync-keep-ours-paths.txt", KEEP)
        for path in ("legacy/a.cpp", "legacy/keep.hpp", "lib/Old.cpp", "lib/Shared.cpp", "docs/ENV.md", "other/Real.cpp"):
            write(self.root, path, LINES)
        commit(self.root, "base")
        git(self.root, "checkout", "-q", "-b", "upstream")
        write(self.root, "legacy/a.cpp", LINES.replace("line 3\n", "line 3 upstream\n"))
        write(self.root, "legacy/keep.hpp", LINES.replace("line 30\n", "line 30 upstream\n"))
        write(self.root, "lib/Old.cpp", LINES.replace("line 3\n", "line 3 upstream\n"))
        write(self.root, "lib/Shared.cpp", LINES.replace("line 3\n", "line 3 upstream\n"))
        write(self.root, "legacy/new.cpp", LINES)
        write(self.root, "other/Real.cpp", LINES.replace("line 20\n", "line 20 upstream\n"))
        write(self.root, "docs/ENV.md", LINES.replace("line 5\n", "line 5 upstream\n").replace("line 35\n", "line 35 upstream\n"))
        commit(self.root, "upstream")
        git(self.root, "checkout", "-q", "main")
        git(self.root, "rm", "-q", "legacy/a.cpp", "lib/Old.cpp")
        write(self.root, "other/Real.cpp", LINES.replace("line 20\n", "line 20 ours\n"))
        write(self.root, "docs/ENV.md", LINES.replace("line 5\n", "line 5 ours\n"))
        commit(self.root, "ours")

    def resolve(self, *arguments):
        git(self.root, "merge", "--no-commit", "--no-ff", "upstream", check=False)
        return subprocess.run([sys.executable, "-I", str(TOOL), *arguments], cwd=self.root, capture_output=True, text=True)

    def test_a_modified_removed_file_stays_deleted(self):
        result = self.resolve()
        self.assertIn("kept deleted: legacy/a.cpp", result.stdout)
        self.assertIn("kept deleted: lib/Old.cpp", result.stdout)
        self.assertFalse(Path(self.root, "legacy/a.cpp").exists())
        self.assertFalse(Path(self.root, "lib/Old.cpp").exists())

    def test_a_file_added_under_a_removed_folder_is_dropped(self):
        result = self.resolve()
        self.assertIn("dropped: legacy/new.cpp", result.stdout)
        self.assertFalse(Path(self.root, "legacy/new.cpp").exists())

    def test_a_kept_file_under_a_removed_folder_takes_the_upstream_change(self):
        self.resolve()
        self.assertIn("line 30 upstream", Path(self.root, "legacy/keep.hpp").read_text(encoding="utf-8"))

    def test_a_shared_file_merges_normally(self):
        self.resolve()
        self.assertIn("line 3 upstream", Path(self.root, "lib/Shared.cpp").read_text(encoding="utf-8"))

    def test_a_real_conflict_stays_and_fails_the_run(self):
        result = self.resolve()
        self.assertEqual(result.returncode, 1)
        self.assertIn("conflict: other/Real.cpp", result.stdout)
        self.assertNotIn("conflict: legacy", result.stdout)
        self.assertNotIn("conflict: lib/Old.cpp", result.stdout)

    def test_conflicting_hunks_of_a_listed_file_go_to_our_side_and_keep_the_rest(self):
        result = self.resolve()
        text = Path(self.root, "docs/ENV.md").read_text(encoding="utf-8")
        self.assertIn("line 5 ours", text)
        self.assertNotIn("line 5 upstream", text)
        self.assertIn("line 35 upstream", text)
        self.assertNotIn("conflict: docs/ENV.md", result.stdout)

    def test_without_a_real_conflict_the_run_succeeds(self):
        git(self.root, "checkout", "-q", "-b", "clean", "main~1")
        git(self.root, "rm", "-q", "legacy/a.cpp", "lib/Old.cpp")
        commit(self.root, "ours without other edits")
        git(self.root, "merge", "--no-commit", "--no-ff", "upstream", check=False)
        result = subprocess.run([sys.executable, "-I", str(TOOL)], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("conflict:", result.stdout)
        git(self.root, "commit", "-q", "-m", "merge")

    def test_relocated_addition_under_removed_directory_is_dropped(self):
        git(self.root, "checkout", "-q", "-b", "rename-base", "main~1")
        for idx in range(6):
            write(self.root, f"legacy/dir/keep_{idx}.cpp", f"int k{idx} = {idx};\n")
        commit(self.root, "rename-base")
        git(self.root, "checkout", "-q", "-b", "rename-theirs", "rename-base")
        write(self.root, "legacy/dir/NewHeader.hpp", "int upstream_only = 1;\n")
        write(self.root, "other/KeepUpstream.hpp", "int keep_me = 2;\n")
        commit(self.root, "rename-theirs add")
        git(self.root, "checkout", "-q", "-b", "rename-ours", "rename-base")
        Path(self.root, "relocated/dir").mkdir(parents=True, exist_ok=True)
        for idx in range(6):
            git(self.root, "mv", f"legacy/dir/keep_{idx}.cpp", f"relocated/dir/keep_{idx}.cpp")
        git(self.root, "rm", "-q", "legacy/a.cpp", "lib/Old.cpp")
        commit(self.root, "rename-ours move")
        git(self.root, "merge", "--no-commit", "--no-ff", "rename-theirs", check=False)
        result = subprocess.run([sys.executable, "-I", str(TOOL)], cwd=self.root, capture_output=True, text=True)
        self.assertIn("relocated/dir/NewHeader.hpp", result.stdout)
        self.assertFalse(Path(self.root, "relocated/dir/NewHeader.hpp").exists())
        self.assertTrue(Path(self.root, "other/KeepUpstream.hpp").exists())

    def test_keep_ours_supports_globs_and_leaves_no_temp_dir(self):
        write(self.root, ".github/sync-keep-ours-paths.txt", "docs/*.md\n")
        git(self.root, "add", ".github/sync-keep-ours-paths.txt")
        commit(self.root, "glob keep-ours")
        result = self.resolve()
        self.assertIn("conflicting hunks resolved to our side: docs/ENV.md", result.stdout)
        self.assertFalse(Path(self.root, ".git-sync-keep-ours").exists())

    def test_prune_fragments_drops_deleted_fragment_and_second_collision_path(self):
        git(self.root, "checkout", "-q", "-b", "frag-base", "main~1")
        write(self.root, "docs/dev/debt/libExample.md", "# libExample\n\n## Stubs\n\n- `Foo` (`Export.cpp:1`): existing\n")
        write(self.root, "docs/dev/debt/changes/deleted-frag.md", "# libExample\n\n## add Stubs\n\n- `Bar` (`Export.cpp:2`): upstream\n")
        write(self.root, "tools/debt_fold.py", (Path(TOOL).parent / "debt_fold.py").read_text(encoding="utf-8"))
        write(self.root, "tools/base_ref.py", (Path(TOOL).parent / "base_ref.py").read_text(encoding="utf-8"))
        write(self.root, "tools/check_conventions.py", "DEBT = 'docs/dev/debt.md'\nDEBT_CHANGES = 'docs/dev/debt/changes/'\nDEBT_DIR = 'docs/dev/debt/'\nimport re\nDEBT_TARGET = re.compile(r'\\(([^():]+)')\ndef debt_entries(): return []\ndef is_debt_fragment(path): return path.startswith(DEBT_CHANGES) and path.endswith('.md') and '/' not in path[len(DEBT_CHANGES):]\n")
        commit(self.root, "frag-base")
        git(self.root, "checkout", "-q", "-b", "frag-theirs", "frag-base")
        write(self.root, "docs/dev/debt/changes/deleted-frag.md", "# libExample\n\n## add Stubs\n\n- `Bar` (`Export.cpp:2`): upstream modified\n")
        write(self.root, "docs/dev/debt/changes/z-theirs-collide.md", "# libExample\n\n## change `Foo`\n\n- `Foo` (`Export.cpp:1`): theirs\n")
        commit(self.root, "frag-theirs")
        git(self.root, "checkout", "-q", "-b", "frag-ours", "frag-base")
        git(self.root, "rm", "-q", "docs/dev/debt/changes/deleted-frag.md")
        write(self.root, "docs/dev/debt/changes/a-ours-collide.md", "# libExample\n\n## change `Foo`\n\n- `Foo` (`Export.cpp:1`): ours\n")
        commit(self.root, "frag-ours")
        git(self.root, "merge", "--no-commit", "--no-ff", "frag-theirs", check=False)
        result = subprocess.run([sys.executable, "-I", str(TOOL), "--prune-fragments"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("docs/dev/debt/changes/deleted-frag.md", result.stdout)
        self.assertIn("docs/dev/debt/changes/z-theirs-collide.md", result.stdout)
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/deleted-frag.md").exists())
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/z-theirs-collide.md").exists())
        self.assertTrue(Path(self.root, "docs/dev/debt/changes/a-ours-collide.md").exists())

    def test_prune_fragments_continues_past_conflicted_present_fragment(self):
        git(self.root, "checkout", "-q", "-b", "pconf-base", "main~1")
        write(self.root, "docs/dev/debt/libExample.md", "# libExample\n\n## Stubs\n\n- `Foo` (`Export.cpp:1`): existing\n")
        write(self.root, "docs/dev/debt/changes/a-conflict.md", "# libExample\n\n## add Stubs\n\n- `Bar` (`Export.cpp:2`): base\n")
        write(self.root, "docs/dev/debt/changes/a-ours-collide.md", "# libExample\n\n## change `Foo`\n\n- `Foo` (`Export.cpp:1`): ours\n")
        write(self.root, "tools/debt_fold.py", (Path(TOOL).parent / "debt_fold.py").read_text(encoding="utf-8"))
        write(self.root, "tools/base_ref.py", (Path(TOOL).parent / "base_ref.py").read_text(encoding="utf-8"))
        write(self.root, "tools/check_conventions.py", "DEBT = 'docs/dev/debt.md'\nDEBT_CHANGES = 'docs/dev/debt/changes/'\nDEBT_DIR = 'docs/dev/debt/'\nimport re\nDEBT_TARGET = re.compile(r'\\(([^():]+)')\ndef debt_entries(): return []\ndef is_debt_fragment(path): return path.startswith(DEBT_CHANGES) and path.endswith('.md') and '/' not in path[len(DEBT_CHANGES):]\n")
        commit(self.root, "pconf-base")
        git(self.root, "checkout", "-q", "-b", "pconf-theirs", "pconf-base")
        write(self.root, "docs/dev/debt/changes/a-conflict.md", "# libExample\n\n## add Stubs\n\n- `Bar` (`Export.cpp:2`): theirs\n")
        write(self.root, "docs/dev/debt/changes/m-theirs-shader.md", "# shader\n\n## add Stubs\n\n- `Baz` (`Shader.cpp:1`): upstream\n")
        write(self.root, "docs/dev/debt/changes/z-theirs-collide.md", "# libExample\n\n## change `Foo`\n\n- `Foo` (`Export.cpp:1`): theirs collide\n")
        commit(self.root, "pconf-theirs")
        git(self.root, "checkout", "-q", "pconf-base")
        write(self.root, "docs/dev/debt/changes/a-conflict.md", "# libExample\n\n## add Stubs\n\n- `Bar` (`Export.cpp:2`): ours\n")
        commit(self.root, "pconf-ours")
        git(self.root, "merge", "--no-commit", "--no-ff", "pconf-theirs", check=False)
        result = subprocess.run([sys.executable, "-I", str(TOOL), "--prune-fragments"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("docs/dev/debt/changes/m-theirs-shader.md", result.stdout)
        self.assertIn("docs/dev/debt/changes/z-theirs-collide.md", result.stdout)
        self.assertIn("conflict: docs/dev/debt/changes/a-conflict.md", result.stdout)
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/m-theirs-shader.md").exists())
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/z-theirs-collide.md").exists())
        self.assertTrue(Path(self.root, "docs/dev/debt/changes/a-conflict.md").exists())
        self.assertIn("<<<<<<<", Path(self.root, "docs/dev/debt/changes/a-conflict.md").read_text(encoding="utf-8"))

    def test_prune_fragments_drops_rename_delete_fragment(self):
        git(self.root, "checkout", "-q", "-b", "rndel-base", "main~1")
        body = "# libExample\n\n## add Stubs\n\n" + "".join(
            f"- `Bar{i}` (`Export.cpp:{i}`): context line {i}\n" for i in range(1, 8)
        )
        write(self.root, "docs/dev/debt/libExample.md", "# libExample\n\n## Stubs\n\n- `Foo` (`Export.cpp:1`): existing\n")
        write(self.root, "docs/dev/debt/changes/old-frag.md", body)
        write(self.root, "tools/debt_fold.py", (Path(TOOL).parent / "debt_fold.py").read_text(encoding="utf-8"))
        write(self.root, "tools/base_ref.py", (Path(TOOL).parent / "base_ref.py").read_text(encoding="utf-8"))
        write(self.root, "tools/check_conventions.py", "DEBT = 'docs/dev/debt.md'\nDEBT_CHANGES = 'docs/dev/debt/changes/'\nDEBT_DIR = 'docs/dev/debt/'\nimport re\nDEBT_TARGET = re.compile(r'\\(([^():]+)')\ndef debt_entries(): return []\ndef is_debt_fragment(path): return path.startswith(DEBT_CHANGES) and path.endswith('.md') and '/' not in path[len(DEBT_CHANGES):]\n")
        commit(self.root, "rndel-base")
        git(self.root, "checkout", "-q", "-b", "rndel-theirs", "rndel-base")
        git(self.root, "mv", "docs/dev/debt/changes/old-frag.md", "docs/dev/debt/changes/new-frag.md")
        write(self.root, "docs/dev/debt/changes/new-frag.md", body + "- `Bar8` (`Export.cpp:8`): renamed upstream\n")
        commit(self.root, "rndel-theirs")
        git(self.root, "checkout", "-q", "rndel-base")
        git(self.root, "rm", "-q", "docs/dev/debt/changes/old-frag.md")
        commit(self.root, "rndel-ours")
        git(self.root, "merge", "--no-commit", "--no-ff", "rndel-theirs", check=False)
        result = subprocess.run([sys.executable, "-I", str(TOOL), "--prune-fragments"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("docs/dev/debt/changes/new-frag.md", result.stdout)
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/old-frag.md").exists())
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/new-frag.md").exists())

    def test_relocated_nested_addition_under_removed_directory_is_dropped(self):
        git(self.root, "checkout", "-q", "-b", "nested-base", "main~1")
        for idx in range(6):
            write(self.root, f"legacy/sub/keep_{idx}.cpp", f"int k{idx} = {idx};\n")
        commit(self.root, "nested-base")
        git(self.root, "checkout", "-q", "-b", "nested-theirs", "nested-base")
        write(self.root, "legacy/sub/Nested.cpp", "int nested_only = 1;\n")
        write(self.root, "other/KeepNested.hpp", "int keep_me = 2;\n")
        commit(self.root, "nested-theirs add")
        git(self.root, "checkout", "-q", "nested-base")
        Path(self.root, "relocated/sub").mkdir(parents=True, exist_ok=True)
        for idx in range(6):
            git(self.root, "mv", f"legacy/sub/keep_{idx}.cpp", f"relocated/sub/keep_{idx}.cpp")
        git(self.root, "rm", "-q", "legacy/a.cpp", "lib/Old.cpp")
        commit(self.root, "nested-ours move")
        git(self.root, "merge", "--no-commit", "--no-ff", "nested-theirs", check=False)
        result = subprocess.run([sys.executable, "-I", str(TOOL)], cwd=self.root, capture_output=True, text=True)
        self.assertIn("relocated/sub/Nested.cpp", result.stdout)
        self.assertFalse(Path(self.root, "relocated/sub/Nested.cpp").exists())
        self.assertTrue(Path(self.root, "other/KeepNested.hpp").exists())

    def test_prune_fragments_continues_past_conflicted_tools_scripts(self):
        git(self.root, "checkout", "-q", "-b", "tconf-base", "main~1")
        write(self.root, "docs/dev/debt/libExample.md", "# libExample\n\n## Stubs\n\n- `Foo` (`Export.cpp:1`): existing\n")
        write(self.root, "tools/debt_fold.py", (Path(TOOL).parent / "debt_fold.py").read_text(encoding="utf-8"))
        write(self.root, "tools/base_ref.py", (Path(TOOL).parent / "base_ref.py").read_text(encoding="utf-8"))
        conv_head = "DEBT = 'docs/dev/debt.md'\nDEBT_CHANGES = 'docs/dev/debt/changes/'\nDEBT_DIR = 'docs/dev/debt/'\nimport re\nDEBT_TARGET = re.compile(r'\\(([^():]+)')\ndef debt_entries(): return []\ndef is_debt_fragment(path): return path.startswith(DEBT_CHANGES) and path.endswith('.md') and '/' not in path[len(DEBT_CHANGES):]\n"
        write(self.root, "tools/check_conventions.py", conv_head + "BASE_FLAG = 0\n")
        commit(self.root, "tconf-base")
        git(self.root, "checkout", "-q", "-b", "tconf-theirs", "tconf-base")
        write(self.root, "tools/check_conventions.py", conv_head + "BASE_FLAG = 1\n")
        write(self.root, "docs/dev/debt/changes/dead-shader.md", "# shader\n\n## add Stubs\n\n- `Baz` (`Shader.cpp:1`): upstream\n")
        commit(self.root, "tconf-theirs")
        git(self.root, "checkout", "-q", "tconf-base")
        write(self.root, "tools/check_conventions.py", conv_head + "BASE_FLAG = 2\n")
        commit(self.root, "tconf-ours")
        git(self.root, "merge", "--no-commit", "--no-ff", "tconf-theirs", check=False)
        result = subprocess.run([sys.executable, "-I", str(TOOL), "--prune-fragments"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("docs/dev/debt/changes/dead-shader.md", result.stdout)
        self.assertIn("conflict: tools/check_conventions.py", result.stdout)
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/dead-shader.md").exists())
        self.assertIn("<<<<<<<", Path(self.root, "tools/check_conventions.py").read_text(encoding="utf-8"))

    def test_prune_fragments_stages_technical_debt_md(self):
        git(self.root, "checkout", "-q", "-b", "tdebt-base", "main~1")
        write(self.root, "docs/dev/TechnicalDebt.md", "# Technical Debt\n\n## Stubs\n\n- `TechFoo` (`Tech.cpp:1`): base\n")
        write(self.root, "docs/dev/debt/libExample.md", "# libExample\n\n## Stubs\n\n- `Foo` (`Export.cpp:1`): existing\n")
        write(self.root, "docs/dev/debt/changes/a-tech-debt.md", "# TechnicalDebt\n\n## change `TechFoo`\n\n- `TechFoo` (`Tech.cpp:1`): updated\n")
        write(self.root, "tools/debt_fold.py", (Path(TOOL).parent / "debt_fold.py").read_text(encoding="utf-8"))
        write(self.root, "tools/base_ref.py", (Path(TOOL).parent / "base_ref.py").read_text(encoding="utf-8"))
        write(self.root, "tools/check_conventions.py", "DEBT = 'docs/dev/TechnicalDebt.md'\nDEBT_CHANGES = 'docs/dev/debt/changes/'\nDEBT_DIR = 'docs/dev/debt/'\nimport re\nDEBT_TARGET = re.compile(r'\\(([^():]+)')\ndef debt_entries(): return []\ndef is_debt_fragment(path): return path.startswith(DEBT_CHANGES) and path.endswith('.md') and '/' not in path[len(DEBT_CHANGES):]\n")
        commit(self.root, "tdebt-base")
        git(self.root, "checkout", "-q", "-b", "tdebt-theirs", "tdebt-base")
        write(self.root, "docs/dev/TechnicalDebt.md", "# Technical Debt\n\n## Stubs\n\n- `TechFoo` (`Tech.cpp:1`): theirs\n")
        write(self.root, "docs/dev/debt/changes/m-theirs-shader.md", "# shader\n\n## add Stubs\n\n- `Baz` (`Shader.cpp:1`): upstream\n")
        commit(self.root, "tdebt-theirs")
        git(self.root, "checkout", "-q", "tdebt-base")
        write(self.root, "docs/dev/TechnicalDebt.md", "# Technical Debt\n\n## Stubs\n\n- `TechFoo` (`Tech.cpp:1`): ours\n")
        commit(self.root, "tdebt-ours")
        git(self.root, "merge", "--no-commit", "--no-ff", "tdebt-theirs", check=False)
        result = subprocess.run([sys.executable, "-I", str(TOOL), "--prune-fragments"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("docs/dev/debt/changes/m-theirs-shader.md", result.stdout)
        self.assertIn("conflict: docs/dev/TechnicalDebt.md", result.stdout)
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/m-theirs-shader.md").exists())
        self.assertTrue(Path(self.root, "docs/dev/debt/changes/a-tech-debt.md").exists())
        self.assertIn("<<<<<<<", Path(self.root, "docs/dev/TechnicalDebt.md").read_text(encoding="utf-8"))

    def test_prune_fragments_preserves_combined_tools_and_debt_conflicts(self):
        git(self.root, "checkout", "-q", "-b", "combo-base", "main~1")
        conv_head = "DEBT = 'docs/dev/TechnicalDebt.md'\nDEBT_CHANGES = 'docs/dev/debt/changes/'\nDEBT_DIR = 'docs/dev/debt/'\nimport re\nDEBT_TARGET = re.compile(r'\\(([^():]+)')\ndef debt_entries(): return []\ndef is_debt_fragment(path): return path.startswith(DEBT_CHANGES) and path.endswith('.md') and '/' not in path[len(DEBT_CHANGES):]\n"
        write(self.root, "tools/debt_fold.py", (Path(TOOL).parent / "debt_fold.py").read_text(encoding="utf-8"))
        write(self.root, "tools/base_ref.py", (Path(TOOL).parent / "base_ref.py").read_text(encoding="utf-8"))
        write(self.root, "tools/check_conventions.py", conv_head + "BASE_FLAG = 0\n")
        write(self.root, "docs/dev/TechnicalDebt.md", "# Technical Debt\n\n## Stubs\n\n- `TechFoo` (`Tech.cpp:1`): base\n")
        write(self.root, "docs/dev/debt/libExample.md", "# libExample\n\n## Stubs\n\n- `Foo` (`Export.cpp:1`): existing\n")
        write(self.root, "docs/dev/debt/changes/a-tech-debt.md", "# TechnicalDebt\n\n## change `TechFoo`\n\n- `TechFoo` (`Tech.cpp:1`): updated\n")
        commit(self.root, "combo-base")
        git(self.root, "checkout", "-q", "-b", "combo-theirs", "combo-base")
        write(self.root, "tools/check_conventions.py", conv_head + "BASE_FLAG = 1\n")
        write(self.root, "docs/dev/TechnicalDebt.md", "# Technical Debt\n\n## Stubs\n\n- `TechFoo` (`Tech.cpp:1`): theirs\n")
        write(self.root, "docs/dev/debt/changes/dead-shader.md", "# shader\n\n## add Stubs\n\n- `Baz` (`Shader.cpp:1`): upstream\n")
        commit(self.root, "combo-theirs")
        git(self.root, "checkout", "-q", "combo-base")
        write(self.root, "tools/check_conventions.py", conv_head + "BASE_FLAG = 2\n")
        write(self.root, "docs/dev/TechnicalDebt.md", "# Technical Debt\n\n## Stubs\n\n- `TechFoo` (`Tech.cpp:1`): ours\n")
        commit(self.root, "combo-ours")
        git(self.root, "merge", "--no-commit", "--no-ff", "combo-theirs", check=False)
        first = subprocess.run([sys.executable, "-I", str(TOOL), "--prune-fragments"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(first.returncode, 1, first.stdout + first.stderr)
        self.assertIn("docs/dev/debt/changes/dead-shader.md", first.stdout)
        self.assertIn("conflict: tools/check_conventions.py", first.stdout)
        self.assertIn("conflict: docs/dev/TechnicalDebt.md", first.stdout)
        self.assertFalse(Path(self.root, "docs/dev/debt/changes/dead-shader.md").exists())
        self.assertTrue(Path(self.root, "docs/dev/debt/changes/a-tech-debt.md").exists())
        self.assertIn("<<<<<<<", Path(self.root, "tools/check_conventions.py").read_text(encoding="utf-8"))
        self.assertIn("<<<<<<<", Path(self.root, "docs/dev/TechnicalDebt.md").read_text(encoding="utf-8"))
        status_before = subprocess.check_output(["git", "status", "--porcelain"], cwd=self.root, text=True)
        second = subprocess.run([sys.executable, "-I", str(TOOL), "--prune-fragments"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(second.returncode, 1, second.stdout + second.stderr)
        status_after = subprocess.check_output(["git", "status", "--porcelain"], cwd=self.root, text=True)
        self.assertEqual(status_after, status_before)


if __name__ == "__main__":
    unittest.main()
