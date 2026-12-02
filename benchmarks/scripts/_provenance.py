#!/usr/bin/env python3
"""Shared clean-git provenance, container digest, and path sanitization helpers for Focaloop benchmarks."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PERSONAL_PATH_RE = re.compile(r"/(?:media|home|Users)/[^/\s\"',;:)>\]]+|/dev/shm/[A-Za-z0-9_.-]+")


def sanitize_str(val: str, repo: Path | None = None) -> str:
    if repo is not None:
        val = val.replace(str(repo.resolve()), "<FOCALOOP_REPO>")
    return PERSONAL_PATH_RE.sub("<LOCAL_BENCH_ROOT>", val)


def sanitize_obj(obj: Any, repo: Path | None = None) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, str):
        return sanitize_str(obj, repo)
    if isinstance(obj, Path):
        return sanitize_str(str(obj), repo)
    if isinstance(obj, list):
        return [sanitize_obj(x, repo) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_obj(x, repo) for x in obj]
    if isinstance(obj, dict):
        return {sanitize_str(str(k), repo): sanitize_obj(v, repo) for k, v in obj.items()}
    return obj


def inspect_git_state(repo: Path, require_clean_git: bool = False) -> dict[str, Any]:
    repo = repo.resolve()
    git_commit = "unknown"
    status_lines: list[str] = []
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        porcelain = subprocess.check_output(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        status_lines = [ln.strip() for ln in porcelain.splitlines() if ln.strip()]
    except Exception as exc:
        if require_clean_git:
            raise SystemExit(f"ERROR: --require-clean-git failed to inspect git state at {repo}: {exc}") from exc

    git_dirty = bool(status_lines)
    if git_dirty:
        diff_sha = "unknown"
        try:
            diff_bytes = subprocess.check_output(
                ["git", "-C", str(repo), "diff", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            diff_sha = hashlib.sha256(diff_bytes).hexdigest()[:12]
        except Exception:
            pass
        sample_files = ", ".join(ln.split()[-1] for ln in status_lines[:8])
        more = "" if len(status_lines) <= 8 else f" (+{len(status_lines) - 8} more)"
        git_status_summary = f"dirty ({len(status_lines)} tracked paths modified: {sample_files}{more}, diff_sha256={diff_sha})"
    else:
        git_status_summary = "clean"

    if require_clean_git and git_dirty:
        raise SystemExit(
            f"ERROR: --require-clean-git rejected dirty repository at {repo}: {git_status_summary}"
        )

    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_status_summary": git_status_summary,
    }


def resolve_container_digest(container_image: str) -> str:
    if not container_image:
        return "host_uncontainerized"
    try:
        out = subprocess.check_output(
            [
                "docker",
                "inspect",
                "--format={{if .RepoDigests}}{{index .RepoDigests 0}} {{end}}{{.Id}}",
                container_image,
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def probe_runtime_versions(
    repo: Path,
    container_image: str = "",
    mount_roots: list[Path] | None = None,
    env: dict[str, str] | None = None,
    conda_tools: tuple[str, ...] = (
        "samtools",
        "bcftools",
        "bwa-mem2",
        "bowtie2",
        "minimap2",
        "macs3",
        "bedtools",
        "gffcompare",
        "compleasm",
        "fastga",
        "kraken2",
        "megahit",
        "rtg-tools",
    ),
    mount_repo_pythonpath: bool = True,
) -> dict[str, Any]:
    probe_code = (
        "import json, pathlib, sys\n"
        "import focaloop\n"
        "vers = {'python': sys.version.split()[0], 'focaloop': focaloop.__version__}\n"
        "try:\n"
        "    import pydeseq2\n"
        "    vers['pydeseq2'] = pydeseq2.__version__\n"
        "except Exception:\n"
        "    pass\n"
        f"wanted = set({list(conda_tools)!r})\n"
        "meta = pathlib.Path('/opt/conda/conda-meta')\n"
        "if meta.is_dir():\n"
        "    for p in sorted(meta.glob('*.json')):\n"
        "        d = json.loads(p.read_text())\n"
        "        if d.get('name') in wanted:\n"
        "            vers[d['name']] = d.get('version', 'unknown')\n"
        "print(json.dumps(vers))\n"
    )
    if container_image:
        dcmd = [
            "docker",
            "run",
            "--rm",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
        ]
        if mount_repo_pythonpath:
            dcmd.extend(["-v", f"{repo.resolve()}:/repo:ro", "-e", "PYTHONPATH=/repo"])
        for r in mount_roots or []:
            dcmd.extend(["-v", f"{r}:{r}"])
        dcmd.extend([container_image, "python", "-c", probe_code])
        out = subprocess.check_output(dcmd, text=True).strip().splitlines()[-1]
        return json.loads(out)
    run_env = dict(env or os.environ)
    repo_str = str(repo.resolve())
    run_env["PYTHONPATH"] = f"{repo_str}:{run_env.get('PYTHONPATH', '')}"
    out = subprocess.check_output([sys.executable, "-c", probe_code], env=run_env, text=True).strip().splitlines()[-1]
    return json.loads(out)


def build_provenance(
    repo: Path,
    container_image: str = "",
    require_clean_git: bool = False,
    mount_roots: list[Path] | None = None,
    env: dict[str, str] | None = None,
    conda_tools: tuple[str, ...] = (
        "samtools",
        "bcftools",
        "bwa-mem2",
        "bowtie2",
        "minimap2",
        "macs3",
        "bedtools",
        "gffcompare",
        "compleasm",
        "fastga",
        "kraken2",
        "megahit",
        "rtg-tools",
    ),
    probe_tools: bool = True,
    mount_repo_pythonpath: bool = True,
    extra_bin_dir: str = "",
) -> dict[str, Any]:
    git_info = inspect_git_state(repo, require_clean_git=require_clean_git)
    tool_versions: dict[str, Any] = {}
    focaloop_ver = "unknown"
    if probe_tools:
        try:
            tool_versions = probe_runtime_versions(
                repo=repo,
                container_image=container_image,
                mount_roots=mount_roots,
                env=env,
                conda_tools=conda_tools,
                mount_repo_pythonpath=mount_repo_pythonpath,
            )
            focaloop_ver = str(tool_versions.get("focaloop", "unknown"))
        except Exception:
            pass
        if extra_bin_dir:
            ext_p = Path(extra_bin_dir)
            for tname, bin_cmd in (("rtg-tools", [str(ext_p / "rtg"), "version"]), ("macs3", [str(ext_p / "macs3"), "--version"])):
                if tname in conda_tools and tname not in tool_versions and Path(bin_cmd[0]).is_file():
                    try:
                        out = subprocess.check_output(bin_cmd, stderr=subprocess.STDOUT, text=True).strip().splitlines()
                        if out:
                            tool_versions[tname] = out[0].strip()
                    except Exception:
                        pass
    if focaloop_ver == "unknown":
        try:
            sys.path.insert(0, str(repo.resolve()))
            import focaloop  # noqa: WPS433

            focaloop_ver = str(focaloop.__version__)
        except Exception:
            focaloop_ver = "unknown"

    return {
        "focaloop_version": focaloop_ver,
        "git_commit": git_info["git_commit"],
        "base_git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "git_status_summary": git_info["git_status_summary"],
        "container_image": container_image or "host_uncontainerized",
        "container_digest": resolve_container_digest(container_image),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sanitized_argv": [sanitize_str(a, repo) for a in sys.argv],
        "tool_versions": tool_versions,
    }


def write_benchmark_json(path: Path, payload: dict[str, Any], repo: Path | None = None) -> None:
    cleaned = sanitize_obj(payload, repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cleaned, indent=2, allow_nan=False) + "\n", encoding="utf-8")
