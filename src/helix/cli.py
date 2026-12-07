"""HELIX command-line interface."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, NoReturn

import click
from rich.markup import escape
from rich.table import Table
from rich.tree import Tree

from helix import __version__
from helix.backends import BACKENDS
from helix.config import load_config
from helix.logging_config import setup_file_logging
from helix.sandbox import run_sandbox_auth_command, sandbox_auth_volume_name
from helix.display import (
    console,
    print_error,
    print_info,
    print_success,
    print_warning,
    format_sample_counts,
    render_frontier_table,
)
from helix.exceptions import ResumeIncompatibleError, print_helix_error
from helix.lineage import LineageEntry, load_lineage
from helix.population import (
    Candidate,
    EvalResult,
    FrontierType,
    ParetoFrontier,
    with_score_means,
)
from helix.state import load_state, save_state
from helix import timing
from helix.worktree import export_candidate, remove_worktree

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HELIX_TOML_TEMPLATE = """\
# helix.toml — HELIX evolutionary configuration
# Run `helix evolve` to start optimising.

# HELIX evolves your whole repo. Each mutation may read, edit, create, or delete
# any file in the project tree. There is no target_file setting.
#
# To restrict what the mutation backend touches, describe constraints in
# agent.background.

# Describe what you want the code to do better.
objective = "Describe the optimisation objective"

[evaluator]
# Command to evaluate a candidate (run from worktree root).
# Without Docker sandboxing, use the SAME environment your evaluator
# dependencies live in, e.g.
#   command = "uv run python evaluate.py"
# or
#   command = "bash run_eval.sh"
# Avoid bare `python3 evaluate.py` unless that interpreter already has every
# evaluator dependency installed.
command = "uv run python evaluate.py"
# protected_files = ["evaluate.py"]  # optional extra evaluator-immutable files
#
# To run evaluation in Docker, set [sandbox].enabled = true and
# [sandbox].evaluator = true, configure [evaluator.sidecar], and make
# command an evaluator-runner command such as:
#   command = "python /runner/evaluate_client.py"
#
# [evaluator.sidecar]
# image = "my-private-evaluator:latest"
# runner_image = "my-evaluator-runner:latest"
# command = "python -m benchmark_server"
# endpoint = "http://helix-evaluator:8080/evaluate"

[env]
# Fixed non-secret env values injected into evaluator and agent subprocesses
# after passthrough_env. Useful for repeatable run-local service endpoints.
# ANTHROPIC_BASE_URL = "https://model-service.example.invalid/v1"
# ANTHROPIC_API_KEY = "dummy"

[evolution]
max_generations = 20
merge_enabled = false

[agent]
backend = "claude"
# model = "sonnet"  # optional backend-specific model
max_turns = 20
# background = "Only modify files under src/. Do not touch tests/ or config/."

[sandbox]
# Recommended for new projects: set enabled=true after Docker is running and
# after `helix sandbox login <backend>`. HELIX keeps this opt-in so machines
# without Docker can still use local workflows.
enabled = false
# evaluator = true  # with enabled = true: run evaluation in Docker through [evaluator.sidecar]
# image = "ghcr.io/ke7/helix-evo-runner-claude:latest"  # optional; defaults from agent.backend
# network = "bridge"
# skip_special_files = true  # skip FIFOs/sockets/devices during workspace sync
# Agent containers mount a persistent Docker auth volume named
# helix-auth-<backend>. Run `helix sandbox login <backend>` once per backend.
"""

_HELIX_DIR = ".helix"

#: Type of every command's ``--dir``.  Resolved to an absolute path because
#: the root is handed to subprocesses that run in other directories: a
#: relative ``--dir proj`` put the seed worktree at proj/proj/.helix/...
_PROJECT_DIR = click.Path(
    exists=True, file_okay=False, resolve_path=True, path_type=Path
)


def _helix_dir(project_root: Path) -> Path:
    return project_root / _HELIX_DIR


def _print_cleanup_hint() -> None:
    print_info(
        "HELIX worktrees and saved state remain on disk after the run. "
        "Run [cyan]helix clean[/cyan] when you want to discard them."
    )


def _handle_keyboard_interrupt(project_root: Path) -> NoReturn:
    state = load_state(project_root)
    if state is None:
        print_warning(
            "Interrupted before HELIX saved resumable state. "
            "You may need to run [cyan]helix clean[/cyan] if worktrees were created."
        )
    else:
        print_warning(
            "Interrupted. Evolution state has been preserved. "
            "Run [cyan]helix resume[/cyan] to continue."
        )
    _print_cleanup_hint()
    raise SystemExit(130)


def _create_initial_gitignore(project_root: Path) -> None:
    """Create a .gitignore with common noise patterns if it doesn't exist."""
    gitignore_path = project_root / ".gitignore"

    # Common noise patterns to exclude
    noise_patterns = [
        "# Python",
        "__pycache__/",
        "*.pyc",
        "*.pyo",
        ".pytest_cache/",
        ".mypy_cache/",
        ".hypothesis/",
        "*.egg-info/",
        "",
        "# Build artifacts",
        "build/",
        "dist/",
        "",
        "# Coverage",
        ".coverage",
        "htmlcov/",
        "",
        "# Environment",
        ".env",
        ".venv/",
        "venv/",
        "",
        "# Other",
        "node_modules/",
        ".DS_Store",
    ]

    if not gitignore_path.exists():
        gitignore_path.write_text("\n".join(noise_patterns) + "\n")


def _ensure_git_repo(project_root: Path) -> None:
    """Initialise git repo if not already present."""
    result = subprocess.run(
        ["git", "rev-parse", "--git-dir"],
        cwd=project_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print_info("No git repository found — initialising one…")
        subprocess.run(["git", "init"], cwd=project_root, check=True)
        # Create .gitignore before git add to filter noise files
        _create_initial_gitignore(project_root)
        subprocess.run(["git", "add", "-A"], cwd=project_root, check=True)
        subprocess.run(
            ["git", "commit", "-m", "helix: initial seed"],
            cwd=project_root,
            check=True,
        )
        print_success("Initialised git repository and committed initial seed.")


def _update_gitignore(project_root: Path) -> None:
    """Ensure ``.helix/`` is listed in .gitignore (creates file if absent)."""
    gitignore = project_root / ".gitignore"
    entry = ".helix/"

    if gitignore.exists():
        content = gitignore.read_text()
        # Check each line to avoid duplicates
        if entry in content.splitlines():
            return
        # Append with a newline separator if file doesn't end with one
        if content and not content.endswith("\n"):
            content += "\n"
        gitignore.write_text(content + entry + "\n")
    else:
        gitignore.write_text(entry + "\n")


def _load_all_evaluations(
    base_dir: Path,
) -> tuple[dict[str, EvalResult], dict[str, str]]:
    """Load saved evaluation results and parse errors from base_dir/evaluations/."""
    results: dict[str, EvalResult] = {}
    errors: dict[str, str] = {}
    eval_dir = base_dir / "evaluations"
    if not eval_dir.exists():
        return results, errors
    for path in eval_dir.glob("*.json"):
        cid = path.stem
        try:
            data = json.loads(path.read_text())
            cid = data["candidate_id"]
            results[cid] = EvalResult.from_dict(data)
        except Exception as exc:
            errors[cid] = f"evaluation file unreadable: {exc}"
    return results, errors


def _reconstruct_frontier(
    base_dir: Path, state: Any
) -> tuple[ParetoFrontier, dict[str, Candidate], list[str]]:
    """Rebuild in-memory ``ParetoFrontier`` from persisted state + evaluations.

    The frontier is constructed with ``state.frontier_type`` rather
    than the class default ``"instance"`` — so read-only display
    commands (``helix frontier``, ``helix best``) show the frontier
    with the SAME axis the evolution run used.  Legacy states (no
    persisted ``frontier_type``) default to ``"instance"`` via
    ``EvolutionState.frontier_type``'s field default, preserving the
    pre-multi-axis display behaviour.
    """
    # ``frontier_type`` is part of ``EvolutionState`` after commit Q;
    # getattr + whitelist narrowing keeps us defensive against an
    # ad-hoc test that passes a mock state without the attribute
    # (or a hand-crafted state.json with a bogus literal).
    _raw_ft = getattr(state, "frontier_type", "instance")
    _valid: tuple[FrontierType, ...] = (
        "instance",
        "objective",
        "hybrid",
        "cartesian",
    )
    frontier_type: FrontierType = _raw_ft if _raw_ft in _valid else "instance"
    frontier = ParetoFrontier(frontier_type=frontier_type)
    candidates: dict[str, Candidate] = {}
    skipped: list[str] = []
    worktrees_dir = base_dir / "worktrees"
    all_results, eval_errors = _load_all_evaluations(base_dir)

    for cid in state.frontier:
        result = all_results.get(cid)
        wt_path = worktrees_dir / cid
        if not wt_path.exists():
            skipped.append(f"{cid}: missing worktree")
            continue
        if result is None:
            skipped.append(
                f"{cid}: {eval_errors.get(cid, 'missing evaluation result')}"
            )
            continue
        try:
            gen = int(cid.split("-")[0].lstrip("g"))
        except (IndexError, ValueError):
            gen = 0
        cand = Candidate(
            id=cid,
            worktree_path=str(wt_path),
            branch_name=f"helix/{cid}",
            generation=gen,
            parent_id=None,
            parent_ids=[],
            operation="restored",
        )
        candidates[cid] = cand
        # As resume does: state.json's sums and counts win over evaluations/.
        frontier.add(
            cand,
            with_score_means(
                result,
                getattr(state, "score_sums", {}),
                getattr(state, "score_counts", {}),
            ),
        )

    return frontier, candidates, skipped


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------


@click.group()
@click.version_option(version=__version__, prog_name="helix")
def cli() -> None:
    """HELIX: Hierarchical Evolution via LLM-Informed eXploration."""


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


@cli.command()
def init() -> None:
    """Initialise HELIX in the current directory."""
    project_root = Path.cwd()
    _ensure_git_repo(project_root)
    _update_gitignore(project_root)

    base_dir = _helix_dir(project_root)
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "worktrees").mkdir(exist_ok=True)
    (base_dir / "evaluations").mkdir(exist_ok=True)

    toml_path = project_root / "helix.toml"
    if toml_path.exists():
        print_warning("helix.toml already exists — not overwriting.")
    else:
        toml_path.write_text(_HELIX_TOML_TEMPLATE)
        print_success("Created helix.toml — edit it before running `helix evolve`.")

    print_success("HELIX initialised.")
    console.print(
        "\n[bold]Next steps:[/bold]\n"
        "  1. Edit [cyan]helix.toml[/cyan] — set your objective and evaluator command.\n"
        "     Make sure [cyan]evaluator.command[/cyan] uses the same environment as your\n"
        "     evaluator dependencies (for example [cyan]uv run python evaluate.py[/cyan]\n"
        "     or [cyan]bash run_eval.sh[/cyan], not whichever [cyan]python3[/cyan] happens\n"
        "     to be on PATH).\n"
        "     If you enable sandboxed evaluation ([cyan]\\[sandbox].evaluator = true[/cyan]),\n"
        "     add [cyan]\\[evaluator.sidecar][/cyan] and use an evaluator-runner command instead.\n"
        "  2. Run [cyan]helix evolve[/cyan] to start evolution.\n"
    )


# ---------------------------------------------------------------------------
# sandbox
# ---------------------------------------------------------------------------


def _parse_extra_hosts(entries: tuple[str, ...]) -> dict[str, str]:
    """Parse ``--extra-host`` CLI values into a ``{host: ip}`` mapping.

    Accepts both ``host=ip`` and ``host:ip`` syntax. The ``=`` form is required
    for IPv6 addresses (which themselves contain ``:``); the ``:`` form uses
    ``rsplit`` so a literal IPv4 address still works. IPv6 addresses may be
    enclosed in square brackets, which are stripped.
    """
    extra_hosts: dict[str, str] = {}
    for entry in entries:
        if "=" in entry:
            host, ip = entry.split("=", 1)
        elif ":" in entry:
            host, ip = entry.rsplit(":", 1)
        else:
            raise click.BadParameter(
                f"--extra-host expects 'host=ip' or 'host:ip', got: {entry!r}"
            )
        host = host.strip()
        ip = ip.strip()
        if ip.startswith("[") and ip.endswith("]"):
            ip = ip[1:-1]
        if not host or not ip:
            raise click.BadParameter(f"--extra-host has empty host or ip: {entry!r}")
        extra_hosts[host] = ip
    return extra_hosts


@cli.group(name="sandbox")
def sandbox_cli() -> None:
    """Manage HELIX Docker sandbox helpers."""


@sandbox_cli.command(name="login")
@click.argument("backend", type=click.Choice(BACKENDS))
@click.option("--image", default=None, help="Override the backend runner image.")
@click.option(
    "--network", default="bridge", show_default=True, help="Docker network mode."
)
@click.option(
    "--add-host-gateway",
    is_flag=True,
    default=False,
    help="Add host.docker.internal for Linux Docker hosts.",
)
@click.option(
    "--extra-host",
    "extra_hosts_list",
    multiple=True,
    help="Add a custom host-to-IP mapping (format: host:ip).",
)
def sandbox_login(
    backend: str,
    image: str | None,
    network: str,
    add_host_gateway: bool,
    extra_hosts_list: tuple[str, ...],
) -> None:
    """Log into a backend inside its persistent sandbox auth volume."""
    import os

    if not os.isatty(0) or not os.isatty(1):
        print_error("sandbox login requires an interactive terminal (TTY).")
        raise SystemExit(1)

    volume = sandbox_auth_volume_name(backend)
    print_info(f"Using Docker auth volume [cyan]{volume}[/cyan].")
    if backend == "agy":
        print_warning(
            "Antigravity CLI does not expose a dedicated login subcommand; "
            "HELIX starts the interactive Antigravity CLI so you can "
            "complete its auth flow."
        )
    elif backend == "pi":
        print_info(
            "pi signs in from inside its TUI: run [cyan]/login[/cyan], pick a "
            "provider, then quit pi."
        )
    extra_hosts = _parse_extra_hosts(extra_hosts_list)
    result = run_sandbox_auth_command(
        backend,
        action="login",
        image=image,
        network=network,
        add_host_gateway=add_host_gateway,
        extra_hosts=extra_hosts,
        interactive=True,
    )
    if result.returncode != 0:
        raise SystemExit(result.returncode)


@sandbox_cli.command(name="status")
@click.argument("backend", required=False, type=click.Choice(BACKENDS))
@click.option("--image", default=None, help="Override the backend runner image.")
@click.option(
    "--network", default="bridge", show_default=True, help="Docker network mode."
)
@click.option(
    "--add-host-gateway",
    is_flag=True,
    default=False,
    help="Add host.docker.internal for Linux Docker hosts.",
)
@click.option(
    "--extra-host",
    "extra_hosts_list",
    multiple=True,
    help="Add a custom host-to-IP mapping (format: host:ip).",
)
def sandbox_status(
    backend: str | None,
    image: str | None,
    network: str,
    add_host_gateway: bool,
    extra_hosts_list: tuple[str, ...],
) -> None:
    """Show login status for one backend or all backends."""
    if image is not None and backend is None:
        raise click.UsageError(
            "--image can only be used when a specific backend is provided."
        )

    backends = [backend] if backend is not None else BACKENDS
    exit_code = 0
    extra_hosts = _parse_extra_hosts(extra_hosts_list)
    for item in backends:
        console.print(f"[bold]{item}[/bold] ({sandbox_auth_volume_name(item)})")
        result = run_sandbox_auth_command(
            item,
            action="status",
            image=image if backend is not None else None,
            network=network,
            add_host_gateway=add_host_gateway,
            extra_hosts=extra_hosts,
        )
        output = (result.stdout or "").strip()
        error = (result.stderr or "").strip()
        if output:
            console.print(output)
        if error:
            console.print(error, style="red")
        if result.returncode != 0:
            exit_code = result.returncode
    if exit_code:
        raise SystemExit(exit_code)


@sandbox_cli.command(name="logout")
@click.argument("backend", type=click.Choice(BACKENDS))
@click.option("--image", default=None, help="Override the backend runner image.")
@click.option(
    "--network", default="bridge", show_default=True, help="Docker network mode."
)
@click.option(
    "--add-host-gateway",
    is_flag=True,
    default=False,
    help="Add host.docker.internal for Linux Docker hosts.",
)
@click.option(
    "--extra-host",
    "extra_hosts_list",
    multiple=True,
    help="Add a custom host-to-IP mapping (format: host:ip).",
)
def sandbox_logout(
    backend: str,
    image: str | None,
    network: str,
    add_host_gateway: bool,
    extra_hosts_list: tuple[str, ...],
) -> None:
    """Log out a backend from its persistent sandbox auth volume."""
    extra_hosts = _parse_extra_hosts(extra_hosts_list)
    result = run_sandbox_auth_command(
        backend,
        action="logout",
        image=image,
        network=network,
        add_host_gateway=add_host_gateway,
        extra_hosts=extra_hosts,
    )
    if result.stdout:
        console.print(result.stdout.strip())
    if result.stderr:
        console.print(result.stderr.strip(), style="red")
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    print_success(f"Logged out sandbox backend {backend!r}.")


# ---------------------------------------------------------------------------
# evolve
# ---------------------------------------------------------------------------


@cli.command(
    help=(
        "Run the HELIX evolutionary loop on the current project. "
        "HELIX evolves your WHOLE REPO — the configured agent backend may read, edit, create, or delete "
        "any file in the project tree in each mutation. "
        "There is no target_file; the candidate is your entire working tree at HEAD.\n\n"
        "Requires a helix.toml file in the project directory. "
        "Run `helix init` first to create one, or see https://ke7.github.io/helix/getting-started/evaluator.html for a minimal config."
    ),
)
@click.option(
    "--config",
    "config_path",
    default="helix.toml",
    show_default=True,
    help="Path to helix.toml config file.",
)
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
@click.option("--objective", default=None, help="Override the objective string.")
@click.option("--evaluator", default=None, help="Override the evaluator command.")
@click.option("--generations", default=None, type=int, help="Override max_generations.")
@click.option(
    "--stop-at-score",
    "stop_at_score",
    default=None,
    type=float,
    help="Override stop_at_score: end the run once the best val score reaches it.",
)
@click.option(
    "--no-merge",
    "no_merge",
    is_flag=True,
    default=False,
    help="Disable merge operations.",
)
@click.option(
    "--backend",
    default=None,
    type=click.Choice(BACKENDS),
    help="Override the mutation backend.",
)
@click.option("--model", default=None, help="Override the backend model.")
@click.option(
    "--effort",
    default=None,
    help=(
        "Override backend reasoning-effort level. Forwarded as --effort to "
        "the 'agy' (low|medium|high) and 'claude' (low|medium|high|xhigh|max) "
        "backends, as "
        "model_reasoning_effort to the 'codex' backend, as --variant to "
        "the 'opencode' backend, and as --thinking to the 'pi' backend "
        "(off|minimal|low|medium|high|xhigh|max); ignored by cursor (a "
        "warning is emitted "
        "when set on a backend that does not support it)."
    ),
)
def evolve(
    config_path: str,
    project_dir: Path | None,
    objective: str | None,
    evaluator: str | None,
    generations: int | None,
    stop_at_score: float | None,
    no_merge: bool,
    backend: str | None,
    model: str | None,
    effort: str | None,
) -> None:
    from helix.evolution import run_evolution

    project_root = project_dir if project_dir is not None else Path.cwd()

    # Fix 2: ensure .helix/ is gitignored before anything else.
    # Git repo creation is handled by create_seed_worktree → worktree._ensure_git_repo.
    _update_gitignore(project_root)

    cfg_file = Path(config_path)
    if not cfg_file.is_absolute():
        cfg_file = project_root / cfg_file

    # CLI overrides are merged into the TOML before its one validation, so a
    # flag gets every check a helix.toml value does, cross-field ones included.
    overrides: dict[str, Any] = {}
    if objective is not None:
        overrides["objective"] = objective
    if evaluator is not None:
        overrides["evaluator"] = {"command": evaluator}
    evolution_overrides: dict[str, Any] = {}
    if generations is not None:
        evolution_overrides["max_generations"] = generations
    if stop_at_score is not None:
        evolution_overrides["stop_at_score"] = stop_at_score
    if no_merge:
        evolution_overrides["merge_enabled"] = False
    if evolution_overrides:
        overrides["evolution"] = evolution_overrides
    agent_overrides = {
        key: value
        for key, value in {"backend": backend, "model": model, "effort": effort}.items()
        if value is not None
    }
    if agent_overrides:
        overrides["agent"] = agent_overrides

    try:
        config = load_config(cfg_file, overrides)
    except FileNotFoundError:
        # Fix 5b: clear actionable error message when helix.toml is missing.
        print_error(
            f"❌ No helix.toml found in {project_root}\n"
            "Run [cyan]helix init[/cyan] first, or cd into a directory that contains one."
        )
        raise SystemExit(1)

    base_dir = _helix_dir(project_root)
    setup_file_logging(base_dir)
    try:
        run_evolution(config, project_root, base_dir)
    except ResumeIncompatibleError as exc:
        # The current config would reinterpret persisted state.  Show the
        # full Rich panel (with operation/phase/suggestion) instead of
        # letting a raw traceback escape from the CLI.
        logger.error("Resume rejected: %s", exc)
        print_helix_error(exc)
        raise SystemExit(2)
    except KeyboardInterrupt:
        _handle_keyboard_interrupt(project_root)
    else:
        _print_cleanup_hint()


# ---------------------------------------------------------------------------
# frontier
# ---------------------------------------------------------------------------


@cli.command("frontier")
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
def frontier_cmd(project_dir: Path | None) -> None:
    """Show the current Pareto frontier."""
    project_root = project_dir if project_dir is not None else Path.cwd()
    base_dir = _helix_dir(project_root)

    state = load_state(project_root)
    if state is None:
        print_warning("No evolution state found. Run `helix evolve` first.")
        return

    frontier, _, skipped = _reconstruct_frontier(base_dir, state)
    for skipped_entry in skipped:
        print_warning(f"Skipping frontier entry: {skipped_entry}")
    render_frontier_table(frontier, frontier.results, state.score_counts)


# ---------------------------------------------------------------------------
# best
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
@click.option(
    "--export",
    "export_path",
    default=None,
    type=click.Path(),
    help="Export best candidate to this path.",
)
def best(project_dir: Path | None, export_path: str | None) -> None:
    """Show the best candidate and optionally export it."""
    project_root = project_dir if project_dir is not None else Path.cwd()
    base_dir = _helix_dir(project_root)

    state = load_state(project_root)
    if state is None:
        print_warning("No evolution state found. Run `helix evolve` first.")
        return

    frontier, candidates, skipped = _reconstruct_frontier(base_dir, state)
    for skipped_entry in skipped:
        print_warning(f"Skipping frontier entry: {skipped_entry}")
    if not frontier._candidates:
        print_warning("Frontier is empty.")
        return

    best_cand = frontier.best()
    best_result = frontier._results.get(best_cand.id)

    console.print(
        f"\n[bold green]Best candidate:[/bold green] [cyan]{best_cand.id}[/cyan]"
    )
    if best_result:
        console.print(f"  Aggregate score: {best_result.aggregate_score():.4f}")
        for k, v in sorted(best_result.scores.items()):
            console.print(f"  {k}: {v:.4f}")

    if export_path:
        dest = Path(export_path)
        if dest.exists():
            print_error(f"Export path already exists: {dest}")
            raise SystemExit(1)
        export_candidate(best_cand, dest)
        print_success(f"Exported best candidate to: {dest}")


# ---------------------------------------------------------------------------
# history
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
def history(project_dir: Path | None) -> None:
    """Show the candidate lineage as a tree."""
    project_root = project_dir if project_dir is not None else Path.cwd()
    base_dir = _helix_dir(project_root)
    lineage_path = base_dir / "lineage.json"

    lineage = load_lineage(lineage_path)
    if not lineage:
        print_warning("No lineage data found. Run `helix evolve` first.")
        return

    # Build tree starting from roots (entries with no parent)
    tree = Tree("[bold blue]HELIX lineage[/bold blue]")
    nodes: dict[str, Tree] = {}

    # Process roots first
    for entry in lineage.values():
        if entry.parent is None:
            node = tree.add(
                f"[cyan]{entry.id}[/cyan]  gen={entry.generation}  op={entry.operation}"
            )
            nodes[entry.id] = node

    # Iteratively attach children (handle arbitrary ordering)
    remaining = [e for e in lineage.values() if e.parent is not None]
    max_iterations = len(remaining) + 1
    iteration = 0
    while remaining and iteration < max_iterations:
        iteration += 1
        still_remaining = []
        for entry in remaining:
            parent_node = nodes.get(entry.parent)  # type: ignore[arg-type]
            if parent_node is not None:
                node = parent_node.add(
                    f"[cyan]{entry.id}[/cyan]  gen={entry.generation}  op={entry.operation}"
                )
                nodes[entry.id] = node
            else:
                still_remaining.append(entry)
        remaining = still_remaining

    # Attach any orphans to the root tree directly
    for entry in remaining:
        node = tree.add(
            f"[cyan]{entry.id}[/cyan]  gen={entry.generation}  op={entry.operation}  "
            f"[dim](orphan)[/dim]"
        )
        nodes[entry.id] = node

    console.print(tree)


# ---------------------------------------------------------------------------
# log
# ---------------------------------------------------------------------------


@cli.command("log")
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
def log_cmd(project_dir: Path | None) -> None:
    """Show every candidate in order: parent, outcome, score and what changed."""
    project_root = project_dir if project_dir is not None else Path.cwd()
    base_dir = _helix_dir(project_root)
    setup_file_logging(base_dir)

    rows = _log_rows(project_root, base_dir)
    if not rows:
        print_warning("No candidates found. Run `helix evolve` first.")
        return

    table = Table(title="Evolution Log", show_lines=True)
    table.add_column("Gen", style="bold cyan", justify="right")
    table.add_column("Candidate", style="cyan")
    table.add_column("Parent", style="cyan")
    table.add_column("Outcome", style="yellow")
    table.add_column("Score", justify="right")
    table.add_column("Files")
    table.add_column("What changed")
    for row in rows:
        table.add_row(*row)
    console.print(table)
    if not any(row[6] for row in rows):
        console.print(
            "[dim]No change summaries recorded; they are written when "
            "evolution.sibling_history is on.[/dim]"
        )


def _log_rows(project_root: Path, base_dir: Path) -> list[tuple[str, ...]]:
    """Join the run's existing records into one row per candidate.

    Read-only: lineage.json gives the order, parents and files changed,
    evaluations/ and attempts/ the outcome and score, and state.json the
    frontier and the change summaries (``sibling_history``).
    """
    lineage = load_lineage(base_dir / "lineage.json")
    if not lineage:
        return []
    evaluations, _ = _load_all_evaluations(base_dir)
    attempts = {r.get("candidate_id"): r for r in _load_attempts(base_dir)}
    state = load_state(project_root)
    if state is not None:
        # As resume does: state.json's sums and counts win over evaluations/.
        evaluations = {
            cid: with_score_means(result, state.score_sums, state.score_counts)
            for cid, result in evaluations.items()
        }
    wins: dict[str, int] = {}
    if state:
        for ids in state.active_frontier.values():
            for cid in ids:
                wins[cid] = wins.get(cid, 0) + 1
    summaries: dict[str, str] = {}
    if state:
        for records in state.sibling_history.values():
            for record in records:
                child, text = record.get("child_id"), record.get("summary")
                if isinstance(child, str) and isinstance(text, str):
                    summaries[child] = _first_sentence(text)

    rows: list[tuple[str, ...]] = []
    def _run_order(entry: LineageEntry) -> tuple[int, int, str]:
        # Ids are g<gen>-<s|m><counter>; sort the counter as a number so g1-s10
        # follows g1-s9, not g1-s1.
        counter = re.search(r"(\d+)$", entry.id)
        return (entry.generation, int(counter.group(1)) if counter else 0, entry.id)

    for entry in sorted(lineage.values(), key=_run_order):
        attempt = attempts.get(entry.id)
        result = evaluations.get(entry.id)
        if attempt is not None:
            info = attempt.get("attempt", {})
            outcome = f"rejected ({info.get('reason', '?')})"
            scores = attempt.get("instance_scores") or {}
            score = (
                f"{sum(scores.values()) / len(scores):.3f} on {info.get('stage', '?')}"
                if scores
                else ""
            )
        elif result is not None:
            n = wins.get(entry.id, 0)
            if not wins:
                # No per-instance front saved (runs from before it existed).
                outcome = "accepted"
            elif not n:
                outcome = "accepted, dominated"
            elif state is not None and state.frontier_type == "instance":
                outcome = f"frontier, best on {n} ids"
            else:
                outcome = "frontier"
            score = f"{result.aggregate_score():.3f}"
            parent_result = evaluations.get(entry.parent or "")
            if parent_result is not None:
                delta = result.aggregate_score() - parent_result.aggregate_score()
                score += f" ({delta:+.3f})"
            if state is not None and state.score_counts:
                score += "\nsamples/id " + format_sample_counts(
                    result.instance_scores, state.score_counts.get(entry.id)
                )
        else:
            outcome, score = "no result", ""
        parent = " + ".join(entry.parents) if entry.parents else "-"
        rows.append(
            (
                str(entry.generation),
                entry.id,
                parent,
                outcome
                if entry.operation != "seed"
                else f"seed, {outcome.removeprefix('accepted, ')}",
                score,
                escape(_files_cell(entry.files_changed)),
                escape(summaries.get(entry.id, "")),
            )
        )
    return rows


def _files_cell(files: list[str], limit: int = 5) -> str:
    """Up to *limit* paths, one per line, then how many more there are."""
    shown = files[:limit]
    if len(files) > limit:
        shown.append(f"... {len(files) - limit} more")
    return "\n".join(shown)


def _first_sentence(text: str) -> str:
    """The first sentence of a change summary, skipping Markdown headings."""
    for block in text.split("\n\n"):
        lines = [ln for ln in block.strip().splitlines() if not ln.startswith("#")]
        if lines:
            paragraph = " ".join(ln.strip() for ln in lines)
            return re.split(r"(?<=[.!?])\s+", paragraph, maxsplit=1)[0]
    return ""


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------


def _fmt_seconds(seconds: float) -> str:
    if seconds < 59.95:
        return f"{seconds:.1f}s"
    whole = round(seconds)
    if whole >= 3600:
        return f"{whole // 3600}h{whole % 3600 // 60:02d}m"
    return f"{whole // 60}m{whole % 60:02d}s"


@cli.command("timing")
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
@click.option(
    "--perfetto",
    "perfetto_path",
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Also write a Chrome trace JSON to open in ui.perfetto.dev.",
)
def timing_cmd(project_dir: Path | None, perfetto_path: Path | None) -> None:
    """Show where the run's time went, from .helix/timing.jsonl."""
    project_root = project_dir if project_dir is not None else Path.cwd()
    trace_path = _helix_dir(project_root) / timing.TIMING_FILE_NAME
    if not trace_path.exists():
        print_warning("No timing trace found. Run `helix evolve` first.")
        return
    records = timing.read_records(trace_path)
    summary = timing.summarize(records)

    fates = ["accepted", "rejected", "undecided", "unattributed"]
    table = Table(title="Work by kind and candidate fate")
    table.add_column("Kind", style="cyan")
    for fate in fates:
        table.add_column(fate.capitalize(), justify="right")
    table.add_column("Total", justify="right", style="bold")
    for kind, by_fate in sorted(
        summary.work.items(), key=lambda item: -sum(item[1].values())
    ):
        table.add_row(
            kind,
            *(_fmt_seconds(by_fate.get(fate, 0.0)) for fate in fates),
            _fmt_seconds(sum(by_fate.values())),
        )
    console.print(table)
    if summary.details:
        inside = Table(title="Inside agent and evaluator calls")
        inside.add_column("Within", style="cyan")
        inside.add_column("Name")
        for column in ("Calls", "Accepted", "Rejected", "Total", "Max"):
            inside.add_column(column, justify="right")
        for (within, source, name), total in sorted(
            summary.details.items(),
            key=lambda item: (item[0][0], item[0][1], -sum(item[1]["seconds"].values())),
        ):
            by_fate = total["seconds"]
            inside.add_row(
                within if source == "transcript" else f"{within} (timed)",
                name,
                str(total["count"]),
                _fmt_seconds(by_fate.get("accepted", 0.0)),
                _fmt_seconds(by_fate.get("rejected", 0.0)),
                _fmt_seconds(sum(by_fate.values())),
                _fmt_seconds(total["max_seconds"]),
            )
        console.print(inside)
    console.print(
        "Candidates: "
        + ", ".join(
            f"{summary.candidates.get(fate, 0)} {fate}" for fate in fates[:3]
        )
    )
    gens = summary.generation_seconds
    if gens:
        slowest = max(gens, key=lambda g: gens[g])
        console.print(
            f"Wall: {_fmt_seconds(summary.run_seconds)} over {len(gens)} "
            f"generations (mean {_fmt_seconds(sum(gens.values()) / len(gens))}, "
            f"slowest gen {slowest}: {_fmt_seconds(gens[slowest])})"
        )
    console.print(
        "[dim]Work adds up across parallel proposal slots, so it can exceed wall time.[/dim]"
    )

    if perfetto_path is not None:
        perfetto_path.write_text(json.dumps(timing.to_perfetto(records)))
        print_success(f"Wrote {perfetto_path}; open it at https://ui.perfetto.dev")


# ---------------------------------------------------------------------------
# attempts helpers
# ---------------------------------------------------------------------------


def _load_attempts(base_dir: Path) -> list[dict[str, Any]]:
    """Load all attempt records from base_dir/attempts/*.json.

    Returns a list sorted by ``(generation, candidate_id)``.
    Malformed files are skipped with a one-line warning to stderr.
    """
    attempts_dir = base_dir / "attempts"
    if not attempts_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(attempts_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text())
            records.append(data)
        except Exception as exc:
            click.echo(
                f"[helix attempts] Warning: skipping malformed file {path}: {exc}",
                err=True,
            )
    records.sort(
        key=lambda r: (
            r.get("attempt", {}).get("generation", 0),
            r.get("candidate_id", ""),
        )
    )
    return records


def _load_skips(base_dir: Path) -> list[dict[str, Any]]:
    """Load all skip records from base_dir/skips/g*.json.

    Each file is a JSON list (NB-1 consolidated format).  Returns a flat
    list sorted by generation.  Malformed files are skipped with a warning.
    """
    skips_dir = base_dir / "skips"
    if not skips_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(skips_dir.glob("g*.json")):
        try:
            data = json.loads(path.read_text())
            if isinstance(data, list):
                records.extend(data)
            else:
                # Pre-NB-1 single-record — wrap for uniform handling
                records.append(data)
        except Exception as exc:
            click.echo(
                f"[helix attempts] Warning: skipping malformed file {path}: {exc}",
                err=True,
            )
    records.sort(key=lambda r: r.get("generation", 0))
    return records


# ---------------------------------------------------------------------------
# attempts
# ---------------------------------------------------------------------------


@cli.command("attempts")
@click.option(
    "--skips",
    "show_skips",
    is_flag=True,
    default=False,
    help="Show perfect-subsample skip records from .helix/skips/ instead of rejected attempts.",
)
@click.option(
    "--generation",
    "generation",
    default=None,
    type=int,
    help="Filter to a specific generation number.",
)
@click.option(
    "--stage",
    "stage",
    default=None,
    type=click.Choice(["minibatch_gate", "train_gate", "val_stage"]),
    help="Filter by rejection gate (attempts view only).",
)
@click.option(
    "--reason",
    "reason_substr",
    default=None,
    help="Filter by reason substring (matched against the reason field).",
)
@click.option(
    "--cid",
    "cid",
    default=None,
    help="Show full JSON detail for one attempt by candidate ID.",
)
@click.option(
    "--json",
    "output_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON to stdout instead of a human table.",
)
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
@click.option(
    "--path",
    "helix_path",
    default=None,
    type=click.Path(path_type=Path),
    hidden=True,
    help="Path to the .helix/ directory itself (older spelling of --dir).",
)
def attempts_cmd(
    show_skips: bool,
    generation: int | None,
    stage: str | None,
    reason_substr: str | None,
    cid: str | None,
    output_json: bool,
    project_dir: Path | None,
    helix_path: Path | None,
) -> None:
    """Show rejected attempt records and perfect-subsample skip records.

    By default lists all rejected mutation attempts from .helix/attempts/,
    sorted chronologically.  Use --skips to view the skip-record surface
    (.helix/skips/) instead.

    Examples:

    \b
      helix attempts                        # all rejected attempts
      helix attempts --generation 12        # only generation 12
      helix attempts --stage minibatch_gate # only minibatch rejections
      helix attempts --skips                # perfect-subsample skips
      helix attempts --skips --generation 12
      helix attempts --cid g12-s4           # full JSON for one attempt
      helix attempts --json | jq '.[].attempt.reason'
    """
    if helix_path is not None:
        base_dir = helix_path.resolve()
    else:
        base_dir = _helix_dir(project_dir if project_dir is not None else Path.cwd())

    # ------------------------------------------------------------------ skips
    if show_skips:
        skips_dir = base_dir / "skips"
        if not skips_dir.exists():
            print_error(
                f"No skips directory found at {skips_dir}.\n"
                "Has helix run produced any perfect-subsample skips yet?"
            )
            raise SystemExit(1)

        records = _load_skips(base_dir)

        if generation is not None:
            records = [r for r in records if r.get("generation") == generation]
        if reason_substr is not None:
            records = [r for r in records if reason_substr in r.get("reason", "")]

        if output_json:
            click.echo(json.dumps(records, indent=2))
            return

        table = Table(title="HELIX Skip Records", show_lines=True)
        table.add_column("Gen", style="bold cyan", justify="right")
        table.add_column("Parent", style="cyan")
        table.add_column("Reason", style="yellow")

        for rec in records:
            table.add_row(
                str(rec.get("generation", "")),
                str(rec.get("parent_id", "")),
                str(rec.get("reason", "")),
            )

        console.print(table)
        if not records:
            print_warning("No skip records match the given filters.")
        return

    # --------------------------------------------------------------- attempts
    attempts_dir = base_dir / "attempts"
    if not attempts_dir.exists():
        print_error(
            f"No attempts directory found at {attempts_dir}.\n"
            "Has helix run produced any rejected attempts yet?"
        )
        raise SystemExit(1)

    records = _load_attempts(base_dir)

    # --cid: full detail for one attempt
    if cid is not None:
        match = next((r for r in records if r.get("candidate_id") == cid), None)
        if match is None:
            print_error(f"No attempt found with candidate_id={cid!r}.")
            raise SystemExit(1)
        click.echo(json.dumps(match, indent=2))
        return

    # Apply filters
    if generation is not None:
        records = [
            r for r in records if r.get("attempt", {}).get("generation") == generation
        ]
    if stage is not None:
        records = [
            r for r in records if r.get("attempt", {}).get("reason") == stage
        ]
    if reason_substr is not None:
        records = [
            r for r in records
            if reason_substr in r.get("attempt", {}).get("reason", "")
        ]

    if output_json:
        click.echo(json.dumps(records, indent=2))
        return

    table = Table(title="HELIX Rejected Attempts", show_lines=True)
    table.add_column("Gen", style="bold cyan", justify="right")
    table.add_column("CID", style="cyan")
    table.add_column("Stage")
    table.add_column("Reason", style="yellow")
    table.add_column("Worktree")

    worktrees_dir = base_dir / "worktrees"
    for rec in records:
        attempt = rec.get("attempt", {})
        rec_cid = rec.get("candidate_id", "")
        gen_val = str(attempt.get("generation", ""))
        stage_val = str(attempt.get("stage", ""))
        reason_val = str(attempt.get("reason", ""))

        # Augment reason display with aggregate score when available
        instance_scores = rec.get("instance_scores", {})
        if instance_scores:
            agg = sum(instance_scores.values()) / len(instance_scores)
            reason_display = f"{reason_val} (score={agg:.2f})"
        else:
            reason_display = reason_val

        # Worktree presence check
        wt = worktrees_dir / rec_cid
        wt_display = str(wt) if wt.exists() else "removed"

        table.add_row(gen_val, rec_cid, stage_val, reason_display, wt_display)

    console.print(table)
    if not records:
        print_warning("No attempt records match the given filters.")


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--config",
    "config_path",
    default="helix.toml",
    show_default=True,
    help="Path to helix.toml config file.",
)
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
def resume(config_path: str, project_dir: Path | None) -> None:
    """Resume from the last completed generation of an evolution run.

    In-flight proposal batches are reconciled rather than resumed slot-by-slot.
    """
    # NOTE: ``resume`` deliberately does NOT expose ``--effort`` (or other
    # agent-config overrides). Switching reasoning effort mid-run would
    # mix candidates produced under different sampling regimes, breaking
    # the comparability assumption that frontier acceptance and GEPA-parity
    # accounting depend on. Effort is set once for the whole run via
    # ``helix evolve --effort`` or the ``[agent]`` section of helix.toml.
    from helix.evolution import run_evolution

    project_root = project_dir if project_dir is not None else Path.cwd()

    # Fix 2: ensure .helix/ is gitignored (idempotent, safe to call on resume too).
    _update_gitignore(project_root)

    base_dir = _helix_dir(project_root)
    setup_file_logging(base_dir)

    state = load_state(project_root)
    if state is None:
        print_warning("No evolution state found. Starting a fresh run instead.")
    else:
        # Check for missing worktrees and drop them from the frontier
        worktrees_dir = base_dir / "worktrees"
        missing: list[str] = []
        for cid in state.frontier:
            wt_path = worktrees_dir / cid
            if not wt_path.exists():
                print_warning(
                    f"Worktree missing for candidate {cid!r} — dropping from frontier."
                )
                missing.append(cid)

        if missing:
            state.frontier = [cid for cid in state.frontier if cid not in missing]
            save_state(state, project_root)

    cfg_file = Path(config_path)
    if not cfg_file.is_absolute():
        cfg_file = project_root / cfg_file

    try:
        config = load_config(cfg_file)
    except FileNotFoundError:
        print_error(f"Config file not found: {cfg_file}")
        raise SystemExit(1)

    print_info(f"Resuming from generation {state.generation if state else 0}…")
    try:
        run_evolution(config, project_root, base_dir)
    except ResumeIncompatibleError as exc:
        logger.error("Resume rejected: %s", exc)
        print_helix_error(exc)
        raise SystemExit(2)
    except KeyboardInterrupt:
        _handle_keyboard_interrupt(project_root)
    else:
        _print_cleanup_hint()


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
def clean(project_dir: Path | None) -> None:
    """Remove all HELIX worktrees and delete the .helix/ directory."""
    project_root = project_dir if project_dir is not None else Path.cwd()
    base_dir = _helix_dir(project_root)
    worktrees_dir = base_dir / "worktrees"
    base_dir_exists = base_dir.exists()

    if base_dir_exists:
        click.confirm(
            "This will remove all worktrees and delete .helix/. Continue?",
            abort=True,
        )
    else:
        print_warning(
            ".helix/ directory not found — pruning stale HELIX git state only."
        )

    # Collect all candidate IDs from state + any orphaned worktree directories
    candidate_ids: list[str] = []
    if base_dir_exists:
        state = load_state(project_root)
        if state is not None:
            candidate_ids.extend(state.frontier)

    # Also scan worktrees directory for any directories not in state
    if base_dir_exists and worktrees_dir.exists():
        for wt_path in worktrees_dir.iterdir():
            if wt_path.is_dir() and wt_path.name not in candidate_ids:
                candidate_ids.append(wt_path.name)

    for cid in candidate_ids:
        wt_path = worktrees_dir / cid
        if wt_path.exists():
            try:
                gen = int(cid.split("-")[0].lstrip("g"))
            except (IndexError, ValueError):
                gen = 0
            cand = Candidate(
                id=cid,
                worktree_path=str(wt_path),
                branch_name=f"helix/{cid}",
                generation=gen,
                parent_id=None,
                parent_ids=[],
                operation="restored",
            )
            try:
                remove_worktree(cand)
                print_info(f"Removed worktree: {cid}")
            except Exception as exc:
                print_warning(f"Could not remove worktree {cid}: {exc}")

    prune = subprocess.run(
        ["git", "worktree", "prune"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if prune.returncode != 0 and prune.stderr.strip():
        print_warning(f"Could not prune git worktrees: {prune.stderr.strip()}")

    branch_result = subprocess.run(
        ["git", "branch", "--list", "helix/*"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if branch_result.returncode == 0:
        branches = [
            b.strip().lstrip("* ").strip()
            for b in branch_result.stdout.splitlines()
            if b.strip()
        ]
        for branch in branches:
            delete = subprocess.run(
                ["git", "branch", "-D", branch],
                cwd=project_root,
                check=False,
                capture_output=True,
                text=True,
            )
            if delete.returncode == 0:
                print_info(f"Removed branch: {branch}")
            elif delete.stderr.strip():
                print_warning(
                    f"Could not remove stale branch {branch}: {delete.stderr.strip()}"
                )

    if base_dir_exists:
        shutil.rmtree(base_dir, ignore_errors=True)
        print_success("Cleaned up .helix/ directory.")
    elif branch_result.returncode == 0 and branch_result.stdout.strip():
        print_success("Pruned stale HELIX git state.")


# ---------------------------------------------------------------------------
# ui
# ---------------------------------------------------------------------------


@cli.command("ui")
@click.option(
    "--config",
    "config_path",
    default="helix.toml",
    show_default=True,
    help="Path to helix.toml config file.",
)
@click.option(
    "--dir",
    "project_dir",
    default=None,
    type=_PROJECT_DIR,
    help="Project root directory (defaults to current working directory).",
)
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Interface to listen on. Anything but loopback exposes scores to the network.",
)
@click.option(
    "--port",
    default=8790,
    show_default=True,
    type=int,
    help="Port to listen on; the next 10 are tried when it is taken.",
)
@click.option(
    "--no-browser",
    "no_browser",
    is_flag=True,
    default=False,
    help="Print the address without opening a browser.",
)
def ui_cmd(
    config_path: str,
    project_dir: Path | None,
    host: str,
    port: int,
    no_browser: bool,
) -> None:
    """Open a read-only live dashboard of this project's run in the browser."""
    from helix.ui.server import serve

    project_root = project_dir if project_dir is not None else Path.cwd()
    cfg_file = Path(config_path)
    if not cfg_file.is_absolute():
        cfg_file = project_root / cfg_file
    if not cfg_file.is_file():
        print_error(f"Config file not found: {cfg_file}")
        raise SystemExit(1)
    try:
        serve(project_root, cfg_file, host, port, open_browser=not no_browser)
    except OSError as exc:
        print_error(str(exc))
        raise SystemExit(1)
