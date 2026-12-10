"""The README and the benchmark command do what a new reader is told they do.

The CLI tree, the server tool registry, the source tree and pyproject.toml
are the sources of truth. The tests also run CLI examples.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

import click
import pytest

from kairn.cli import main
from kairn.models.experience import VALID_TYPES
from kairn.relevance import RELEVANCE_KINDS

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
BENCHMARKS = (ROOT / "BENCHMARKS.md").read_text(encoding="utf-8")


def _run(
    *args: str, env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    full_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", **(env or {})}
    return subprocess.run(
        [sys.executable, "-m", "kairn.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=full_env,
        cwd=cwd,
        check=False,
    )


def _ok(*args: str, **kwargs) -> str:
    proc = _run(*args, **kwargs)
    assert proc.returncode == 0, f"{args}\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    return proc.stdout


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "brain"
    _ok("init", str(workspace))
    return workspace


def _flat(text: str) -> str:
    """Rich wraps long lines at the terminal width; compare on single spaces."""
    return re.sub(r"\s+", " ", text)


# --- the CLI section lists every command ------------------------------------


def _leaf_commands(group: click.Group, prefix: str = "kairn") -> dict[str, click.Command]:
    leaves: dict[str, click.Command] = {}
    for name, command in group.commands.items():
        path = f"{prefix} {name}"
        if isinstance(command, click.Group):
            leaves.update(_leaf_commands(command, path))
        else:
            leaves[path] = command
    return leaves


LEAVES = _leaf_commands(main)


def _cli_lines() -> list[str]:
    section = README.split("\n## CLI\n", 1)[1].split("\n## ", 1)[0]
    block = re.search(r"```bash\n(.*?)```", section, re.DOTALL)
    assert block, "the README's CLI section has no bash block"
    return [line for line in block.group(1).splitlines() if line.startswith("kairn ")]


def _lines_for(command_path: str) -> list[str]:
    return [
        line for line in _cli_lines() if line == command_path or line.startswith(command_path + " ")
    ]


def test_the_command_tree_is_not_empty() -> None:
    """An empty tree would make every test below pass while checking nothing."""
    assert "kairn learn" in LEAVES
    assert "kairn import git" in LEAVES
    assert len(LEAVES) >= 27


@pytest.mark.parametrize("command_path", sorted(LEAVES))
def test_every_command_is_listed(command_path: str) -> None:
    assert _lines_for(command_path), f"{command_path} is missing from the README's CLI section"


@pytest.mark.parametrize("command_path", sorted(LEAVES))
def test_required_flags_and_arguments_are_shown(command_path: str) -> None:
    shown = " ".join(line.split("  #")[0] for line in _lines_for(command_path))
    for param in LEAVES[command_path].params:
        if not param.required:
            continue
        if isinstance(param, click.Option):
            flag = max(param.opts, key=len)
            assert flag in shown.split(), (
                f"{command_path} needs {flag}, the README does not show it"
            )
        else:
            name = f"<{param.name}"
            assert name in shown and f"[{name}" not in shown, (
                f"{command_path} needs {name}>, the README does not show it as required"
            )


def test_every_listed_command_and_flag_exists() -> None:
    for line in _cli_lines():
        words = line.split("#")[0].split()
        matches = [path for path in LEAVES if words[: len(path.split())] == path.split()]
        assert matches, f"the README lists a command that does not exist: {line}"
        known = {opt for param in LEAVES[matches[0]].params for opt in param.opts}
        for word in words:
            if word.startswith("-"):
                assert word in known, f"the README lists a flag that does not exist: {line}"


def test_the_lines_a_new_reader_needs_are_exact() -> None:
    """Optional in click, but the command does nothing useful without them."""
    lines = _cli_lines()
    assert any(line.startswith("kairn serve --init") for line in lines)
    assert any(line.startswith("kairn recall <path> --topic") for line in lines)
    learn = next(line for line in lines if line.startswith("kairn learn "))
    for kind in VALID_TYPES:
        assert kind in learn, f"the learn line does not name the type {kind}"


# --- the recall example is a real run ----------------------------------------

FACT = (
    "we chose Postgres over SQLite for the analytics service because we needed concurrent writers"
)
TOPIC = "postgres analytics concurrent"
RELEVANCE_PARAGRAPH = README.split("**Read `relevance_kind`", 1)[1].split("\n\n", 1)[0]


def _recall(workspace: Path, *extra: str, topic: str = TOPIC) -> dict[str, dict]:
    out = _ok("recall", str(workspace), "--topic", topic, *extra)
    return {row["source"]: row for row in json.loads(out)["results"]}


def _readme_json_blocks() -> list[dict]:
    return [
        json.loads(raw)
        for raw in re.findall(r"```json\n(\{.*?\})\n```", README, re.DOTALL)
        if '"_v"' in raw
    ]


def _recall_example() -> dict:
    examples = [block for block in _readme_json_blocks() if "results" in block]
    assert len(examples) == 1, "expected exactly one recall example in the README"
    return examples[0]


def test_the_recall_example_matches_a_real_run(tmp_path: Path) -> None:
    example = _recall_example()["results"]
    assert example[0]["description"] == FACT
    workspace = _workspace(tmp_path)
    _ok("learn", str(workspace), "--content", FACT, "--type", "decision")
    real = json.loads(_ok("recall", str(workspace), "--topic", TOPIC))["results"]

    assert [row["source"] for row in example] == [row["source"] for row in real]
    for shown, measured in zip(example, real, strict=True):
        assert set(shown) == set(measured), f"fields differ for {shown['source']}"
        for field in set(shown) - {"id"}:
            assert shown[field] == measured[field], f"{shown['source']} field {field} differs"


def test_every_relevance_kind_is_explained() -> None:
    for kind in RELEVANCE_KINDS:
        assert f"`{kind}`" in RELEVANCE_PARAGRAPH, (
            f"the README does not explain relevance_kind {kind}"
        )


def test_the_small_store_score_is_explained() -> None:
    """A new reader's first recall shows a score near zero. Say why, and what changes it."""
    assert "1e-06" in RELEVANCE_PARAGRAPH
    assert "SQLite" in RELEVANCE_PARAGRAPH
    assert "0.0" in RELEVANCE_PARAGRAPH, "a topic with a word the fact lacks scores 0.0; say so"


def test_the_small_store_claims_hold(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    _ok("learn", str(workspace), "--content", FACT, "--type", "decision")

    assert set(_recall(workspace, "--min-relevance", "0.1")) == {"experience"}
    partial = _recall(workspace, topic="postgres analytics kubernetes")
    assert partial["node"]["relevance"] == 0.0
    assert partial["experience"]["relevance"] == 0.0

    for number in range(8):
        _ok(
            "learn",
            str(workspace),
            "--content",
            f"unrelated note {number} about backups",
            "--type",
            "pattern",
        )
    grown = _recall(workspace)
    assert grown["node"]["relevance"] > 0.3
    assert grown["experience"]["relevance"] > 0.3


# --- benchmark and demo stay out of the reader's real workspace --------------


def _digest(workspace: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(workspace.iterdir())
        if path.is_file()
    }


def test_benchmark_leaves_a_named_workspace_untouched(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    before_status = _ok("status", str(workspace))
    before = _digest(workspace)
    assert "kairn.db" in before, "the check would pass on an empty folder"

    proc = _run("benchmark", str(workspace), "--nodes", "20")

    assert proc.returncode == 0, proc.stderr
    assert _digest(workspace) == before
    assert _ok("status", str(workspace)) == before_status
    assert "Insert" in proc.stdout
    assert "temporary" in _flat(proc.stdout).lower()
    assert "Legacy relation" not in proc.stdout + proc.stderr


def test_benchmark_needs_no_workspace_and_removes_its_own(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = {"TMPDIR": str(scratch), "TEMP": str(scratch), "TMP": str(scratch)}

    out = _ok("benchmark", "--nodes", "20", env=env, cwd=tmp_path)

    assert "Insert" in out
    assert list(scratch.iterdir()) == [], "the temporary workspace was left behind"
    assert not (tmp_path / "kairn.db").exists()


def test_benchmark_does_not_create_a_named_folder_that_is_missing(tmp_path: Path) -> None:
    missing = tmp_path / "not-a-workspace"
    _ok("benchmark", str(missing), "--nodes", "20")
    assert not missing.exists()


def test_benchmark_refuses_a_node_count_below_one() -> None:
    for bad in ("0", "-5"):
        assert _run("benchmark", "--nodes", bad).returncode != 0


def test_benchmark_line_does_not_advertise_the_unused_path() -> None:
    assert "<path>" not in " ".join(_lines_for("kairn benchmark")).split("#")[0]


def test_the_team_workspace_commands_say_they_are_separate() -> None:
    lines = _lines_for("kairn workspace create")
    assert lines and "~/.kairn" in lines[0], "create writes under ~/.kairn, not to a <path>"
    assert "KAIRN_JWT_SECRET" in _lines_for("kairn workspace join")[0]


def test_the_demo_count_in_the_readme_is_true(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    _ok("demo", str(workspace))
    status = json.loads(_ok("status", str(workspace)))
    assert (status["nodes"], status["edges"], status["experiences"]) == (2, 1, 2)
    assert "two nodes, one edge and two experiences" in README


def test_docs_do_not_point_benchmark_or_demo_at_the_real_workspace() -> None:
    assert "kairn benchmark ~/brain" not in README
    assert "kairn demo ~/brain" not in README
    assert "kairn benchmark <workspace>" not in BENCHMARKS


def test_the_demo_warning_names_what_it_writes() -> None:
    lines = [line for line in README.splitlines() if "kairn demo" in line]
    assert lines, "the README no longer mentions kairn demo"
    assert all("sample data" in line for line in lines), lines
    assert all("Interactive" not in line for line in lines), "it asks nothing while it runs"
    demo_help = _flat(_ok("demo", "--help"))
    assert "sample data" in demo_help
    assert "Interactive" not in demo_help


async def _registered_tool_names(db_path: Path) -> list[str]:
    from kairn.server import create_server

    server = create_server(str(db_path))
    if hasattr(server, "list_tools"):
        return [tool.name for tool in await server.list_tools()]
    return list(await server.get_tools())


@pytest.fixture
def registered_tool_names(tmp_path: Path) -> list[str]:
    return asyncio.run(_registered_tool_names(tmp_path / "unused.db"))


def _tool_groups() -> list[tuple[str, int, list[str]]]:
    heading = re.search(r"^## \d+ Tools \(`?kn_`? prefix\)", README, re.MULTILINE)
    assert heading, "README is missing the MCP tools section"
    section = re.split(r"\n## ", README[heading.end():], maxsplit=1)[0]
    groups = []
    for block in section.split("\n### ")[1:]:
        title, _, body = block.partition("\n")
        group = re.fullmatch(r"(.+?) \((\d+)\)", title.strip())
        assert group, f"README tool group needs a name and count: {title}"
        names = re.findall(r"^\|\s*`(kn_\w+)`\s*\|", body, re.MULTILINE)
        groups.append((group[1], int(group[2]), names))
    assert groups, "README MCP tools section has no groups"
    return groups


def _project_tree() -> str:
    section = re.search(
        r"^### Project Structure\s*\n```[^\n]*\nsrc/kairn/\n(.*?)^```",
        README,
        re.MULTILINE | re.DOTALL,
    )
    assert section, "README is missing the Project Structure tree rooted at src/kairn/"
    return section[1].rstrip()


def test_readme_mcp_tool_totals(registered_tool_names: list[str]) -> None:
    total = len(registered_tool_names)
    count = r"(\d+)[ \t]+(?:MCP[ \t]+)?tools?\b"
    claims = (
        ("feature bullet", README, rf"^- \*\*{count}\*\*"),
        ("Quick Start", README, rf"^Restart your editor\. Kairn's {count} appear\b"),
        ("Which tool when", README, rf"^### Which tool when\n\n{count}"),
        ("tools heading", README, rf"^## {count} \(`?kn_`? prefix\)"),
        ("architecture block", README, rf"^FastMCP Server \({count}\)$"),
        ("server.py tree comment", _project_tree(), rf"^[├└]── server\.py[ \t]+#.*\+ {count}"),
    )
    for site, text, pattern in claims:
        counts = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        assert counts, f"README {site} is missing its MCP tool total"
        assert all(int(value) == total for value in counts), (
            f"README {site} claims {counts} tools with {total} registered tools"
        )


def test_readme_tool_groups(registered_tool_names: list[str]) -> None:
    groups = _tool_groups()
    for group, count, names in groups:
        assert count == len(names), (
            f"README {group} heading claims {count} tools with {len(names)} rows"
        )

    documented = Counter(name for _, _, names in groups for name in names)
    expected = Counter(dict.fromkeys(registered_tool_names, 1))
    assert documented == expected, (
        f"README tool rows missing {dict(expected - documented)} "
        f"or unknown/repeated {dict(documented - expected)}"
    )


def test_readme_project_structure() -> None:
    group_counts = {group: count for group, count, _ in _tool_groups()}
    tree_groups = {
        "GraphEngine": "Graph",
        "ProjectMemory": "Project Memory",
        "ExperienceEngine": "Experience Memory",
        "IdeaEngine": "Ideas",
        "IntelligenceLayer": "Intelligence",
    }
    source = ROOT / "src" / "kairn"
    paths = [source]
    documented = set()
    errors = []
    for line in _project_tree().splitlines():
        entry = re.fullmatch(r"((?:[│ ] {3})*)[├└]── (\S+)(?:\s+#\s*(.*))?", line)
        assert entry, f"README Project Structure has an invalid tree entry: {line}"
        indent, name, comment = entry.groups()
        depth = len(indent) // 4
        assert depth < len(paths), f"README Project Structure has no parent for {name}"
        path = paths[depth] / name
        documented.add(path)
        paths[depth + 1:] = [path] if name.endswith("/") else []
        exists = path.is_dir() if name.endswith("/") else path.is_file()
        if not exists:
            errors.append(f"{path.relative_to(ROOT)} is missing")

        if count := re.search(r"\((\d+) tools?\)", comment or "", re.IGNORECASE):
            label = comment[:count.start()].strip()
            group = tree_groups.get(label, label)
            expected = group_counts.get(group)
            if expected != int(count[1]):
                errors.append(f"{label} claims {count[1]} tools, {group} heading count is {expected}")

    expected_paths = set()
    for module in source.rglob("*.py"):
        if "__pycache__" in module.relative_to(source).parts or not module.is_file():
            continue
        if module.name != "__init__.py":
            expected_paths.add(module)
        expected_paths.update(parent for parent in module.parents if source in parent.parents)
    if (source / "schema").is_dir():
        expected_paths.add(source / "schema")
    for path in sorted(expected_paths - documented):
        errors.append(f"{path.relative_to(ROOT)} is missing from the README tree")

    assert not errors, "README Project Structure: " + ", ".join(errors)


def test_readme_python_floor() -> None:
    with (ROOT / "pyproject.toml").open("rb") as config:
        requirement = tomllib.load(config)["project"]["requires-python"]
    floor = re.search(r"(?:^|,)\s*>=\s*(\d+(?:\.\d+)+)", requirement)
    assert floor, f"pyproject.toml requires-python has no inclusive floor: {requirement}"
    install_claims = re.findall(
        r"^\|[ \t]*PyPI[ \t]*\|([^|\n]*)\|", README, re.IGNORECASE | re.MULTILINE
    )
    versions = re.findall(
        r"\bPython\s+`?\s*(?:>=\s*)?(\d+(?:\.\d+)+)",
        "\n".join(install_claims),
        re.IGNORECASE,
    )
    assert versions, f"README is missing the Python floor ({requirement} in pyproject.toml)"
    expected_floor = tuple(map(int, floor[1].split(".")))
    assert all(tuple(map(int, version.split("."))) == expected_floor for version in versions), (
        f"README Python floor {versions} disagrees with pyproject.toml requires-python {requirement}"
    )
