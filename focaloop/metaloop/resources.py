"""Cgroup v1/v2 MemoryMax detection and dynamic resource budgeting for MetaLoop."""

from __future__ import annotations

import os
from pathlib import Path


def detect_memory_budget_bytes(default_gib: float = 32.0) -> int:
    """Read Linux cgroup v2/v1 memory ceiling or /proc/meminfo MemAvailable."""
    candidates: list[int] = []
    env_override = os.environ.get("FOCALOOP_MAX_RAM_BYTES", "").strip()
    if env_override.isdigit() and int(env_override) > 0:
        return int(env_override)

    # Cgroup v2 (including user systemd scope via /proc/self/cgroup)
    cg_paths = [Path("/sys/fs/cgroup/memory.max")]
    proc_cg = Path("/proc/self/cgroup")
    if proc_cg.is_file():
        for ln in proc_cg.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.split(":", 2)
            if len(parts) == 3 and parts[2].startswith("/"):
                rel = parts[2].lstrip("/")
                cg_paths.append(Path("/sys/fs/cgroup") / rel / "memory.max")
    for p in cg_paths:
        if p.is_file():
            raw = p.read_text(encoding="utf-8", errors="replace").strip()
            if raw.isdigit():
                val = int(raw)
                if 0 < val < (1 << 50):
                    candidates.append(val)

    # Cgroup v1
    v1 = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if v1.is_file():
        raw = v1.read_text(encoding="utf-8", errors="replace").strip()
        if raw.isdigit():
            val = int(raw)
            if 0 < val < (1 << 50):
                candidates.append(val)

    # Host /proc/meminfo
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for ln in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("MemTotal:"):
                kb = int(ln.split()[1])
                candidates.append(kb * 1024)
                break

    if candidates:
        return min(candidates)
    return int(default_gib * (1 << 30))


def choose_assembly_memory_bytes(mem_budget_bytes: int) -> int:
    """Reserve 20% headroom under cgroup MemoryMax so MEGAHIT/SPAdes never OOM."""
    safe = int(mem_budget_bytes * 0.78)
    return max(2 << 30, safe)
