"""Typed `.focaloop.yml` blueprint model and strict validator.

A blueprint declares *what* a focal loop computes (modality, kernel pool,
conditioner, stop gate, traps, outputs), while a run spec declares *which* data.
`validate_blueprint` returns every violation at once so authors fix a file in
one pass, and `load_blueprint` raises `BlueprintError` carrying that list.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MODALITIES = ("expression", "variants", "annotation", "assembly", "chromatin", "metagenomics", "query", "bait")
TRAP_CODES = ("LOW_MAP_RATE", "TIE_SYMMETRY_FAIL", "BYTE_CAP_UNCONVERGED", "CONFOUNDED_DESIGN")
TRAP_ACTIONS = ("abort", "warn")
KNOWN_KERNELS = (
    "kmer_eq",        # builtin tie-retaining canonical k-mer equivalence-class kernel
    "kmer_besthit",   # builtin best-hit kernel (breaks ties, tournament baseline)
    "kmer_bait",      # builtin Stage-0 bait screen
    "bwa_spa",        # classic bwa, single-end + all hits: bwa mem -S -P -a (no pair rescue / tie collapse)
    "bwa-mem2",
    "strobealign",
    "minimap2",
    "bowtie2",
    "salmon",
    "piscem",
)
OUTPUT_KINDS = ("table", "telemetry", "state", "verdict", "bed")
CONDITIONER_METHODS = ("em", "none")

KNOWN_REGIME_FACTS: dict[str, str] = {
    "n_targets": "num",
    "n_assemblies": "num",
    "n_samples": "num",
    "has_decoy": "bool",
    "modality": "str",
    "layout": "str",
    "has_allele_counts": "bool",
    "gpu_available": "bool",
    "weights_absent": "bool",
    "has_long_reads": "bool",
}
KNOWN_REGIME_SET_KEYS = frozenset({
    "k",
    "conditioning",
    "decoy_sieve",
    "decoy_filter",
    "mode",
    "aligner",
    "method",
})

TOP_LEVEL_KEYS = {
    "id", "name", "version", "modality", "description", "container", "regime_rules",
    "kernel_pool", "conditioner", "stop_gate", "traps", "outputs", "variants", "citations",
}
REQUIRED_KEYS = ("id", "name", "version", "modality", "container", "regime_rules",
                 "kernel_pool", "conditioner", "stop_gate", "traps", "outputs")
ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,63}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+([+-][0-9A-Za-z.]+)?$")
CONTAINER_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*(:[A-Za-z0-9._+-]+)?(@sha256:[0-9a-f]{64})?$")


class BlueprintError(ValueError):
    def __init__(self, errors: list[str], source: str = "<blueprint>") -> None:
        self.errors = list(errors)
        super().__init__(f"{source}: " + ", ".join(errors))


@dataclass(frozen=True)
class RegimeRule:
    name: str
    when: str
    set: dict[str, Any]


@dataclass(frozen=True)
class TournamentConfig:
    real_reads: int = 25_000
    synthetic_per_regime: int = 600
    n_regimes: int = 5
    tie_symmetry_min: float = 0.80
    k: int = 31
    seed: int = 42


@dataclass(frozen=True)
class KernelPool:
    kernels: tuple[str, ...]
    tournament: TournamentConfig


@dataclass(frozen=True)
class ConditionerConfig:
    method: str = "em"
    max_iter: int = 200
    tol: float = 1e-6
    dirichlet_alpha: float = 0.5
    external_priors: bool = False


@dataclass(frozen=True)
class StopGateConfig:
    block_bytes: int = 65_536
    max_bytes: int = 64 * 1024 * 1024
    holdout_fraction: float = 0.10
    min_posterior_precision: float = 25.0
    max_tech_var_fraction: float = 0.25
    delta_tol: float = 0.02
    min_iterations: int = 2


@dataclass(frozen=True)
class Trap:
    code: str
    action: str
    threshold: float | None


@dataclass(frozen=True)
class OutputDecl:
    name: str
    kind: str
    format: str


@dataclass(frozen=True)
class Blueprint:
    id: str
    name: str
    version: str
    modality: str
    container: str
    regime_rules: tuple[RegimeRule, ...]
    kernel_pool: KernelPool
    conditioner: ConditionerConfig
    stop_gate: StopGateConfig
    traps: dict[str, Trap]
    outputs: tuple[OutputDecl, ...]
    description: str = ""
    variants: dict[str, Any] = field(default_factory=dict)
    citations: tuple[str, ...] = ()
    source_path: str | None = None

    def trap(self, code: str) -> Trap:
        return self.traps[code]


def _num(errors: list[str], where: str, val: Any, lo: float | None = None, hi: float | None = None,
         integer: bool = False) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or (integer and not isinstance(val, int)):
        errors.append(f"{where}: expected {'integer' if integer else 'number'}, got {val!r}")
        return
    if lo is not None and val < lo:
        errors.append(f"{where}: {val} < minimum {lo}")
    if hi is not None and val > hi:
        errors.append(f"{where}: {val} > maximum {hi}")


def _check_keys(errors: list[str], where: str, obj: dict, allowed: set[str]) -> None:
    for k in obj:
        if k not in allowed:
            errors.append(f"{where}: unknown key {k!r}")


def _classify_term(node: ast.AST) -> tuple[str, str, Any]:
    """Return ``(kind, value_type, literal_or_name)`` where kind is ``'fact'`` or ``'lit'``."""
    if isinstance(node, ast.Name):
        if node.id in ("true", "false"):
            return ("lit", "bool", node.id == "true")
        if node.id in KNOWN_REGIME_FACTS:
            return ("fact", KNOWN_REGIME_FACTS[node.id], node.id)
        raise ValueError(f"unknown regime fact {node.id!r} (allowed: {sorted(KNOWN_REGIME_FACTS)})")
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool):
            return ("lit", "bool", v)
        if isinstance(v, (int, float)):
            return ("lit", "num", v)
        if isinstance(v, str):
            return ("lit", "str", v)
        raise ValueError(f"unsupported literal {v!r} in regime predicate")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
            val = -node.operand.value if isinstance(node.op, ast.USub) else +node.operand.value
            return ("lit", "num", val)
    raise ValueError(f"unsupported expression {ast.dump(node)} in regime predicate")


def _validate_predicate_node(node: ast.AST) -> None:
    if isinstance(node, ast.BoolOp):
        if not isinstance(node.op, (ast.And, ast.Or)):
            raise ValueError(f"unsupported boolean operator {type(node.op).__name__}")
        for v in node.values:
            _validate_predicate_node(v)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        _validate_predicate_node(node.operand)
        return
    if isinstance(node, ast.Name):
        if node.id in ("true", "false"):
            return
        if node.id in KNOWN_REGIME_FACTS and KNOWN_REGIME_FACTS[node.id] == "bool":
            return
        if node.id in KNOWN_REGIME_FACTS:
            raise ValueError(f"non-boolean fact {node.id!r} must be used in a comparison")
        raise ValueError(f"unknown regime fact {node.id!r} (allowed: {sorted(KNOWN_REGIME_FACTS)})")
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return
    if isinstance(node, ast.Compare):
        terms = [node.left, *node.comparators]
        classified = [_classify_term(t) for t in terms]
        if not any(k == "fact" for k, _, _ in classified):
            raise ValueError("comparison in regime predicate must reference at least one known fact")
        for op, (_, t_lhs, _), (_, t_rhs, _) in zip(node.ops, classified[:-1], classified[1:]):
            if not isinstance(op, (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                raise ValueError(f"unsupported comparison operator {type(op).__name__}")
            if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                if t_lhs != "num" or t_rhs != "num":
                    raise ValueError(f"ordered comparison requires numeric operands, got {t_lhs} vs {t_rhs}")
            else:
                if t_lhs != t_rhs:
                    raise ValueError(f"incompatible operand types in comparison ({t_lhs} vs {t_rhs})")
        return
    raise ValueError(f"unsupported syntax {type(node).__name__} in regime predicate")


def _parse_predicate(expr: str) -> ast.AST | None:
    s = expr.strip()
    if not s:
        raise ValueError("regime predicate cannot be empty")
    if s == "always":
        return None
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid predicate syntax {expr!r}: {exc.msg}") from exc
    _validate_predicate_node(tree.body)
    return tree.body


def validate_blueprint(doc: Any) -> list[str]:
    """Return a list of human-readable violations (empty list == valid)."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["blueprint root must be a mapping"]
    _check_keys(errors, "root", doc, TOP_LEVEL_KEYS)
    for k in REQUIRED_KEYS:
        if k not in doc:
            errors.append(f"root: missing required key {k!r}")

    bid = doc.get("id")
    if "id" in doc and (not isinstance(bid, str) or not ID_RE.match(bid)):
        errors.append(f"id: {bid!r} must match {ID_RE.pattern}")
    name = doc.get("name")
    if "name" in doc and (not isinstance(name, str) or len(name.strip()) < 5):
        errors.append("name: must be a string of at least 5 characters")
    ver = doc.get("version")
    if "version" in doc and (not isinstance(ver, str) or not VERSION_RE.match(ver)):
        errors.append(f"version: {ver!r} must be a quoted semantic version like \"0.1.0\"")
    modality = doc.get("modality")
    if "modality" in doc and modality not in MODALITIES:
        errors.append(f"modality: {modality!r} not in {list(MODALITIES)}")
    cont = doc.get("container")
    if "container" in doc and (not isinstance(cont, str) or not CONTAINER_RE.match(cont) or ":" not in cont
                               or cont.endswith(":latest")):
        errors.append(f"container: {cont!r} must be a pinned image reference (registry/name:tag, not :latest)")

    rules = doc.get("regime_rules")
    if "regime_rules" in doc:
        if not isinstance(rules, list):
            errors.append("regime_rules: must be a list")
        else:
            seen: set[str] = set()
            for i, r in enumerate(rules):
                w = f"regime_rules[{i}]"
                if not isinstance(r, dict):
                    errors.append(f"{w}: must be a mapping")
                    continue
                _check_keys(errors, w, r, {"name", "when", "set"})
                for req in ("name", "when", "set"):
                    if req not in r:
                        errors.append(f"{w}: missing {req!r}")
                if isinstance(r.get("name"), str):
                    if r["name"] in seen:
                        errors.append(f"{w}: duplicate rule name {r['name']!r}")
                    seen.add(r["name"])
                if "when" in r:
                    if not isinstance(r["when"], str):
                        errors.append(f"{w}.when: must be a string predicate")
                    else:
                        try:
                            _parse_predicate(r["when"])
                        except ValueError as exc:
                            errors.append(f"{w}.when: {exc}")
                if "set" in r:
                    if not isinstance(r["set"], dict):
                        errors.append(f"{w}.set: must be a mapping")
                    else:
                        rset = r["set"]
                        _check_keys(errors, f"{w}.set", rset, set(KNOWN_REGIME_SET_KEYS))
                        if "k" in rset:
                            _num(errors, f"{w}.set.k", rset["k"], 11, 31, integer=True)
                        if "method" in rset and rset["method"] not in CONDITIONER_METHODS:
                            errors.append(f"{w}.set.method: {rset['method']!r} not in {list(CONDITIONER_METHODS)}")

    pool = doc.get("kernel_pool")
    if "kernel_pool" in doc:
        if not isinstance(pool, dict):
            errors.append("kernel_pool: must be a mapping with 'kernels' and 'tournament'")
        else:
            _check_keys(errors, "kernel_pool", pool, {"kernels", "tournament"})
            ks = pool.get("kernels")
            if not isinstance(ks, list):
                errors.append("kernel_pool.kernels: must be a list")
            else:
                for k in ks:
                    if k not in KNOWN_KERNELS:
                        errors.append(f"kernel_pool.kernels: unknown kernel {k!r}")
                if len(set(ks)) != len(ks):
                    errors.append("kernel_pool.kernels: duplicate kernels")
                if modality in ("expression", "variants", "assembly", "metagenomics", "chromatin") and not ks:
                    errors.append(f"kernel_pool.kernels: modality {modality!r} needs at least one kernel")
                if modality == "query" and ks:
                    errors.append("kernel_pool.kernels: query modality reads zero new bytes and must declare no kernels")
                if modality == "bait" and ks != ["kmer_bait"]:
                    errors.append("kernel_pool.kernels: bait modality must declare exactly ['kmer_bait']")
            t = pool.get("tournament", {})
            if not isinstance(t, dict):
                errors.append("kernel_pool.tournament: must be a mapping")
            else:
                _check_keys(errors, "kernel_pool.tournament", t,
                            {"real_reads", "synthetic_per_regime", "n_regimes", "tie_symmetry_min", "k", "seed"})
                if "real_reads" in t:
                    _num(errors, "kernel_pool.tournament.real_reads", t["real_reads"], 0, 10_000_000, integer=True)
                if "synthetic_per_regime" in t:
                    _num(errors, "kernel_pool.tournament.synthetic_per_regime", t["synthetic_per_regime"], 0, 100_000, integer=True)
                if "n_regimes" in t and t["n_regimes"] != 5:
                    errors.append("kernel_pool.tournament.n_regimes: must be 5")
                if "tie_symmetry_min" in t:
                    _num(errors, "kernel_pool.tournament.tie_symmetry_min", t["tie_symmetry_min"], 0.80, 1.0)
                if "k" in t:
                    _num(errors, "kernel_pool.tournament.k", t["k"], 11, 31, integer=True)
                if "seed" in t:
                    _num(errors, "kernel_pool.tournament.seed", t["seed"], 0, None, integer=True)

    cond = doc.get("conditioner")
    if "conditioner" in doc:
        if not isinstance(cond, dict):
            errors.append("conditioner: must be a mapping")
        else:
            _check_keys(errors, "conditioner", cond, {"method", "max_iter", "tol", "dirichlet_alpha", "external_priors"})
            if cond.get("method", "em") not in CONDITIONER_METHODS:
                errors.append(f"conditioner.method: {cond.get('method')!r} not in {list(CONDITIONER_METHODS)}")
            if "max_iter" in cond:
                _num(errors, "conditioner.max_iter", cond["max_iter"], 1, 100_000, integer=True)
            if "tol" in cond:
                _num(errors, "conditioner.tol", cond["tol"], 0.0, 1.0)
            if "dirichlet_alpha" in cond:
                _num(errors, "conditioner.dirichlet_alpha", cond["dirichlet_alpha"], 0.0, 100.0)
            if "external_priors" in cond and not isinstance(cond["external_priors"], bool):
                errors.append("conditioner.external_priors: must be boolean")

    gate = doc.get("stop_gate")
    if "stop_gate" in doc:
        if not isinstance(gate, dict):
            errors.append("stop_gate: must be a mapping")
        else:
            _check_keys(errors, "stop_gate", gate, {"block_bytes", "max_bytes", "holdout_fraction",
                                                   "min_posterior_precision", "max_tech_var_fraction",
                                                   "delta_tol", "min_iterations"})
            if "block_bytes" in gate:
                _num(errors, "stop_gate.block_bytes", gate["block_bytes"], 1024, 1 << 30, integer=True)
            if "max_bytes" in gate:
                _num(errors, "stop_gate.max_bytes", gate["max_bytes"], 0, None, integer=True)
            if "block_bytes" in gate and "max_bytes" in gate and isinstance(gate["max_bytes"], int) \
                    and isinstance(gate["block_bytes"], int) and 0 < gate["max_bytes"] < gate["block_bytes"]:
                errors.append("stop_gate.max_bytes: must be >= block_bytes (or 0 for zero-byte modalities)")
            if "holdout_fraction" in gate:
                _num(errors, "stop_gate.holdout_fraction", gate["holdout_fraction"], 0.0, 0.5)
            if "min_posterior_precision" in gate:
                _num(errors, "stop_gate.min_posterior_precision", gate["min_posterior_precision"], 0.0, None)
            if "max_tech_var_fraction" in gate:
                _num(errors, "stop_gate.max_tech_var_fraction", gate["max_tech_var_fraction"], 0.0, 1.0)
            if "delta_tol" in gate:
                _num(errors, "stop_gate.delta_tol", gate["delta_tol"], 0.0, 10.0)
            if "min_iterations" in gate:
                _num(errors, "stop_gate.min_iterations", gate["min_iterations"], 1, 10_000, integer=True)
            if modality == "query" and gate.get("max_bytes", 0) != 0:
                errors.append("stop_gate.max_bytes: query modality must be 0 (zero new bytes)")

    traps = doc.get("traps")
    if "traps" in doc:
        if not isinstance(traps, dict):
            errors.append("traps: must be a mapping of trap code -> {action, threshold}")
        else:
            for code in traps:
                if code not in TRAP_CODES:
                    errors.append(f"traps: unknown trap code {code!r}")
            for code in TRAP_CODES:
                if code not in traps:
                    errors.append(f"traps: missing required trap {code!r}")
                    continue
                spec = traps[code]
                if not isinstance(spec, dict):
                    errors.append(f"traps.{code}: must be a mapping")
                    continue
                _check_keys(errors, f"traps.{code}", spec, {"action", "threshold"})
                if spec.get("action") not in TRAP_ACTIONS:
                    errors.append(f"traps.{code}.action: must be one of {list(TRAP_ACTIONS)}")
                if spec.get("threshold") is not None:
                    _num(errors, f"traps.{code}.threshold", spec["threshold"], 0.0, 1.0)
            ts = traps.get("TIE_SYMMETRY_FAIL")
            if isinstance(ts, dict) and isinstance(ts.get("threshold"), (int, float)) and ts["threshold"] < 0.80:
                errors.append("traps.TIE_SYMMETRY_FAIL.threshold: mate-tie symmetry gate must be >= 0.80")

    outs = doc.get("outputs")
    if "outputs" in doc:
        if not isinstance(outs, list) or not outs:
            errors.append("outputs: must be a non-empty list")
        else:
            names: set[str] = set()
            for i, o in enumerate(outs):
                w = f"outputs[{i}]"
                if not isinstance(o, dict):
                    errors.append(f"{w}: must be a mapping")
                    continue
                _check_keys(errors, w, o, {"name", "kind", "format"})
                for req in ("name", "kind", "format"):
                    if req not in o:
                        errors.append(f"{w}: missing {req!r}")
                if o.get("kind") is not None and o.get("kind") not in OUTPUT_KINDS:
                    errors.append(f"{w}.kind: {o.get('kind')!r} not in {list(OUTPUT_KINDS)}")
                if o.get("name") in names:
                    errors.append(f"{w}: duplicate output name {o.get('name')!r}")
                names.add(o.get("name"))
            kinds = {o.get("kind") for o in outs if isinstance(o, dict)}
            if "telemetry" not in kinds:
                errors.append("outputs: must declare a 'telemetry' output (traps are reported there)")

    variants = doc.get("variants")
    if variants is not None:
        if modality != "variants":
            errors.append("variants: block only allowed for modality 'variants'")
        elif not isinstance(variants, dict):
            errors.append("variants: must be a mapping")
        else:
            _check_keys(errors, "variants", variants, {"min_alt_reads", "cnv_genes", "deletion_genes",
                                                      "host_decoy", "single_copy_controls", "fws"})
    cites = doc.get("citations")
    if cites is not None and (not isinstance(cites, list) or not all(isinstance(c, str) for c in cites)):
        errors.append("citations: must be a list of DOI strings")
    return errors


def blueprint_from_dict(doc: dict, source: str = "<blueprint>") -> Blueprint:
    errors = validate_blueprint(doc)
    if errors:
        raise BlueprintError(errors, source)
    pool = doc["kernel_pool"]
    t = pool.get("tournament", {}) or {}
    traps = {
        code: Trap(code=code, action=spec["action"], threshold=spec.get("threshold"))
        for code, spec in doc["traps"].items()
    }
    return Blueprint(
        id=doc["id"],
        name=doc["name"],
        version=doc["version"],
        modality=doc["modality"],
        container=doc["container"],
        description=doc.get("description", ""),
        regime_rules=tuple(RegimeRule(r["name"], r["when"], dict(r["set"])) for r in doc["regime_rules"]),
        kernel_pool=KernelPool(tuple(pool.get("kernels", [])), TournamentConfig(**t)),
        conditioner=ConditionerConfig(**doc["conditioner"]),
        stop_gate=StopGateConfig(**doc["stop_gate"]),
        traps=traps,
        outputs=tuple(OutputDecl(o["name"], o["kind"], o["format"]) for o in doc["outputs"]),
        variants=dict(doc.get("variants") or {}),
        citations=tuple(doc.get("citations") or ()),
        source_path=source,
    )


def blueprint_search_path() -> list[Path]:
    env = os.environ.get("FOCALOOP_BLUEPRINT_PATH")
    paths = [Path(p) for p in env.split(os.pathsep) if p] if env else []
    paths.append(Path("/opt/focaloop/blueprints"))
    paths.append(Path(__file__).resolve().parent / "blueprints")
    paths.append(Path(__file__).resolve().parent.parent / "blueprints")
    return paths


def resolve_blueprint_path(ref: str | Path) -> Path:
    """Accept a file path or a builtin blueprint id (looked up on the blueprint search path)."""
    p = Path(ref)
    if p.is_file():
        return p
    if p.is_dir() and (p / "blueprint.focaloop.yml").is_file():
        return p / "blueprint.focaloop.yml"
    if isinstance(ref, str) and ID_RE.match(ref):
        for base in blueprint_search_path():
            cand = base / ref / "blueprint.focaloop.yml"
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"blueprint {ref!r} not found as a file or builtin id")


def load_blueprint(ref: str | Path) -> Blueprint:
    path = resolve_blueprint_path(ref)
    with open(path, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    return blueprint_from_dict(doc, source=str(path))


def regime_settings(bp: Blueprint, facts: dict[str, Any]) -> dict[str, Any]:
    """Evaluate `regime_rules` against run facts, applying unconditional `always` defaults before specific rules.

    Predicates are validated AST boolean expressions (`and`, `or`, `not`, comparisons against
    known regime facts, or `always`).
    """
    out: dict[str, Any] = {}
    for rule in bp.regime_rules:
        if rule.when.strip() == "always":
            out.update(rule.set)
    for rule in bp.regime_rules:
        if rule.when.strip() != "always" and _eval_predicate(rule.when, facts):
            out.update(rule.set)
    return out


_MISSING = object()


def _eval_term(node: ast.AST, facts: dict[str, Any]) -> Any:
    kind, _, val = _classify_term(node)
    if kind == "lit":
        return val
    return facts.get(val, _MISSING)


def _eval_node(node: ast.AST, facts: dict[str, Any]) -> Any:
    if isinstance(node, ast.BoolOp):
        vals = [_eval_node(v, facts) for v in node.values]
        if isinstance(node.op, ast.And):
            if any(v is False for v in vals):
                return False
            if any(v is _MISSING for v in vals):
                return _MISSING
            return True
        if any(v is True for v in vals):
            return True
        if any(v is _MISSING for v in vals):
            return _MISSING
        return False
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        sub = _eval_node(node.operand, facts)
        if sub is _MISSING:
            return _MISSING
        return not bool(sub)
    if isinstance(node, ast.Name):
        if node.id in ("true", "false"):
            return node.id == "true"
        v = facts.get(node.id, _MISSING)
        if v is _MISSING or v is None:
            return _MISSING
        return bool(v)
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.Compare):
        terms = [_eval_term(t, facts) for t in [node.left, *node.comparators]]
        if any(t is _MISSING or t is None for t in terms):
            return _MISSING
        for op, lhs, rhs in zip(node.ops, terms[:-1], terms[1:]):
            if isinstance(op, ast.Eq):
                ok = lhs == rhs
            elif isinstance(op, ast.NotEq):
                ok = lhs != rhs
            elif isinstance(op, ast.Lt):
                ok = lhs < rhs
            elif isinstance(op, ast.LtE):
                ok = lhs <= rhs
            elif isinstance(op, ast.Gt):
                ok = lhs > rhs
            elif isinstance(op, ast.GtE):
                ok = lhs >= rhs
            else:
                raise ValueError(f"unsupported comparison operator {type(op).__name__}")
            if not ok:
                return False
        return True
    raise ValueError(f"unsupported predicate AST node {type(node).__name__}")


def _eval_predicate(expr: str, facts: dict[str, Any]) -> bool:
    body = _parse_predicate(expr)
    if body is None:
        return True
    return _eval_node(body, facts) is True
