"""
Pack solution source files into solution.json.

Walks the source directory matching `language` in config.toml and bundles every
file (recursively) into a Solution JSON for submission. The recursive walk is
required for python solutions where the entry-point file imports a subpackage
(e.g. main.py → gdn_blackwell/...); flashinfer-bench's `pack_solution_from_files`
only picks up top-level files and silently drops subdirectories, producing a
runtime ModuleNotFoundError on the worker.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import tomllib
except ImportError:
    import tomli as tomllib

from flashinfer_bench import Solution


# Skip these path components and file extensions when walking the source tree.
_SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".git", ".pytest_cache"}
_SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".swp", ".bak"}


def load_config() -> dict:
    config_path = PROJECT_ROOT / "config.toml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "rb") as f:
        return tomllib.load(f)


def _collect_sources(source_dir: Path) -> list[dict]:
    """Recursively collect every file under source_dir as {path, content} dicts.

    Paths are relative to source_dir, posix-style (matches the baseline JSON's
    convention so nested packages like gdn_blackwell/gdn.py are addressable).
    """
    sources = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if path.suffix in _SKIP_SUFFIXES:
            continue
        rel = path.relative_to(source_dir).as_posix()
        sources.append({"path": rel, "content": path.read_text()})
    return sources


def pack_solution(output_path: Path = None) -> Path:
    config = load_config()
    solution_config = config["solution"]
    build_config = config["build"]

    language = build_config["language"]
    entry_point = build_config["entry_point"]

    if language == "triton":
        source_dir = PROJECT_ROOT / "solution" / "triton"
    elif language == "cuda":
        source_dir = PROJECT_ROOT / "solution" / "cuda"
    elif language == "python":
        source_dir = PROJECT_ROOT / "solution" / "python"
    else:
        raise ValueError(f"Unsupported language: {language}")

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    sources = _collect_sources(source_dir)
    if not sources:
        raise RuntimeError(f"No source files found under {source_dir}")

    spec = {
        "language": language,
        "target_hardware": ["NVIDIA_B200"],
        "entry_point": entry_point,
        "destination_passing_style": build_config.get("destination_passing_style", True),
    }
    binding = build_config.get("binding")
    if binding:
        spec["binding"] = binding
    deps = build_config.get("dependencies")
    if deps:
        spec["dependencies"] = list(deps)

    solution_dict = {
        "name": solution_config["name"],
        "definition": solution_config["definition"],
        "author": solution_config["author"],
        "spec": spec,
        "sources": sources,
    }

    solution = Solution.model_validate(solution_dict)

    if output_path is None:
        output_path = PROJECT_ROOT / "solution.json"
    output_path.write_text(solution.model_dump_json(indent=2))

    print(f"Solution packed: {output_path}")
    print(f"  Name: {solution.name}")
    print(f"  Definition: {solution.definition}")
    print(f"  Author: {solution.author}")
    print(f"  Language: {language}")
    print(f"  Files ({len(sources)}):")
    for s in sources:
        print(f"    {s['path']} ({len(s['content'])} chars)")

    return output_path


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Pack solution files into solution.json")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output path for solution.json (default: ./solution.json)")
    args = parser.parse_args()

    try:
        pack_solution(args.output)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
