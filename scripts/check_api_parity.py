"""Verify API parity of zero_chex exclusively against ml-ecosystem-snapshots v0.0.11 (chex_v0.1.92.json)."""

from __future__ import annotations

import importlib
import importlib.resources
import inspect
import os
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ml_ecosystem_snapshots import (
    EnvelopeAndHydratedPhase,
    Invalid,
    ProvenSnapshot,
    audit_module_sources,
    extract_snapshot,
    format_snapshot_error,
    load_op_schema_catalog,
    prove_envelope_valid,
    upgrade_to_hydrated,
)
from ml_ecosystem_snapshots.cli.resolver import resolve_snapshot_path
from ml_ecosystem_snapshots.frameworks.chex import CANONICAL_CHEX_OPS
from ml_ecosystem_snapshots.serialization import load_json_data
from ml_switcheroo_types import Err, Ok

import zero_chex

MERGED_WAVE05_CHEX_SYMBOLS: frozenset[str] = frozenset(
    {
        "ArrayDType",
        "ArrayNumpy",
        "ChexVariantType",
        "ChexifyChecks",
        "PRNGKey",
        "assert_tree_all_finite",
        "assert_trees_all_close",
        "assert_trees_all_close_ulp",
        "assert_trees_all_equal",
    }
)


def resolve_default_chex_snapshot() -> str:
    """Resolve ``chex_v0.1.92.json`` via ``ml_ecosystem_snapshots.cli.resolver.resolve_snapshot_path``.

    Returns:
        Filesystem path to ``chex_v0.1.92.json`` inside ``ml_ecosystem_snapshots``.
    """
    resolved = resolve_snapshot_path("chex")
    if isinstance(resolved, Ok):
        return str(resolved.value)
    return str(importlib.resources.files("ml_ecosystem_snapshots.snapshots").joinpath("chex_v0.1.92.json"))


DEFAULT_CACHED_CHEX_SNAPSHOT: str = resolve_default_chex_snapshot()

REQUIRED_SUBMODULES: tuple[str, ...] = (
    "assertions",
    "dataclass",
    "dataclasses",
    "devices",
    "mocks",
    "scalars",
    "trees",
    "types",
    "utils",
    "variants",
    "_algebra",
    "_algebra.dialect",
    "_algebra.errors",
    "_algebra.identifiers",
    "_algebra.witnesses",
    "_src",
    "_src.asserts",
    "_src.asserts.basic",
    "_src.asserts.scalar",
    "_src.asserts.tensors",
    "_src.asserts.trees",
    "_src.asserts_chexify",
    "_src.asserts_internal",
    "_src.classes",
    "_src.dataclass",
    "_src.dimensions",
    "_src.fake",
    "_src.misc",
    "_src.pytypes",
    "_src.restrict_backends",
    "_src.tree_util",
    "_src.types",
    "_src.variants",
    "_src.warnings",
)

REQUIRED_CLASS_FIELDS: dict[str, tuple[str, ...]] = {
    "ChexVariantType": ("WITH_JIT", "WITHOUT_JIT", "WITH_DEVICE", "WITHOUT_DEVICE", "WITH_PMAP"),
    "ChexifyChecks": ("user", "nan", "index", "div", "float", "automatic", "all"),
    "Device": ("platform", "id"),
    "Dimensions": ("__getitem__", "__setitem__", "__delitem__"),
    "PyTreeDef": ("node_type", "keys", "children", "custom_cls", "num_leaves"),
    "TestCase": ("variant",),
}


def _collect_hydrated_names(proven: ProvenSnapshot[EnvelopeAndHydratedPhase]) -> set[str]:
    """Collect bare Chex symbol and alias names from a hydrated ``ProvenSnapshot[EnvelopeAndHydratedPhase]``.

    Args:
        proven: Verified and hydrated ``ProvenSnapshot`` witness.

    Returns:
        Set of bare Chex API symbol names.
    """
    names: set[str] = set()
    for _cat_name, refs in proven.hydrated_categories:
        for ref in refs:
            if ref.api_path and "." in ref.api_path:
                names.add(ref.api_path.split(".", 1)[1])
            for alias in ref.aliases or ():
                if "." in alias:
                    names.add(alias.split(".", 1)[1])
    return names


def load_proven_chex_snapshot(cached_path: str) -> ProvenSnapshot[EnvelopeAndHydratedPhase] | None:
    """Load, prove, and hydrate a Chex snapshot JSON envelope into ``ProvenSnapshot[EnvelopeAndHydratedPhase]``.

    Args:
        cached_path: Filesystem path to ``chex_v0.1.92.json``.

    Returns:
        Hydrated ``ProvenSnapshot[EnvelopeAndHydratedPhase]``, or ``None`` if ``cached_path`` does not exist.
    """
    if not os.path.exists(cached_path):
        return None
    loaded = load_json_data(cached_path)
    assert not isinstance(loaded, Err) and isinstance(loaded.value, dict), (
        f"Failed loading snapshot JSON at {cached_path}"
    )
    env_val = prove_envelope_valid(loaded.value)
    assert not isinstance(env_val, Invalid), (
        f"Invalid snapshot envelope at {cached_path}: {format_snapshot_error(env_val.errors.head)}"
    )
    hyd_val = upgrade_to_hydrated(env_val.value)
    assert not isinstance(hyd_val, Invalid), (
        f"Failed hydrating snapshot at {cached_path}: {format_snapshot_error(hyd_val.errors.head)}"
    )
    return hyd_val.value


def load_cached_proven_chex_names(cached_path: str) -> set[str]:
    """Load, prove, and hydrate a JSON snapshot file on disk into verified Chex symbol names.

    Args:
        cached_path: Filesystem path to a Chex snapshot JSON envelope.

    Returns:
        Set of hydrated Chex API symbol names, or an empty set if ``cached_path`` does not exist.
    """
    proven = load_proven_chex_snapshot(cached_path)
    if proven is None:
        return set()
    return _collect_hydrated_names(proven)


def load_chex_catalog_names() -> set[str]:
    """Load operator names and aliases from ``ml_ecosystem_snapshots`` ``catalogs/chex_ops.json``.

    Returns:
        Set of operator and alias names defined in ``catalogs/chex_ops.json``.
    """
    cat_res = load_op_schema_catalog("chex")
    assert isinstance(cat_res, Ok), f"load_op_schema_catalog('chex') failed: {cat_res}"
    names: set[str] = set()
    for schema in cat_res.value.values():
        names.add(schema.name)
        for alias in schema.aliases:
            names.add(alias)
    return names


def extract_proven_chex_snapshot_names(
    cached_snapshot_path: str = DEFAULT_CACHED_CHEX_SNAPSHOT,
) -> set[str]:
    """Extract and hydrate ``ProvenSnapshot[EnvelopeAndHydratedPhase]`` Chex symbol names via v0.0.11 APIs.

    Args:
        cached_snapshot_path: Path to the bundled ``chex_v0.1.92.json`` snapshot envelope.

    Returns:
        Union of hydrated Chex API symbol names from live ``extract_snapshot("chex")`` and ``cached_snapshot_path``.
    """
    snap_res = extract_snapshot("chex")
    assert not isinstance(snap_res, Err), f"extract_snapshot('chex') failed: {format_snapshot_error(snap_res.error)}"
    hyd_val = upgrade_to_hydrated(snap_res.value)
    assert not isinstance(hyd_val, Invalid), (
        f"upgrade_to_hydrated('chex') failed: {format_snapshot_error(hyd_val.errors.head)}"
    )
    live_names = _collect_hydrated_names(hyd_val.value)
    cached_names = load_cached_proven_chex_names(cached_snapshot_path)
    return live_names | cached_names


def extract_snapshot_param_names(signature_str: str) -> list[str]:
    """Extract parameter names from a formatted signature string.

    Args:
        signature_str: The raw signature string to parse.

    Returns:
        Ordered list of parameter names.
    """
    inner = signature_str.strip()
    if inner.startswith("("):
        inner = inner[1:]
    if ") ->" in inner:
        inner = inner.rsplit(") ->", 1)[0]
    elif inner.endswith(")"):
        inner = inner[:-1]
    if not inner.strip():
        return []

    params: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in inner:
        if ch in "([{":
            depth += 1
            current.append(ch)
        elif ch in ")]}":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            params.append(_clean_param_name("".join(current).strip()))
            current = []
        else:
            current.append(ch)
    tail = "".join(current).strip()
    if tail:
        params.append(_clean_param_name(tail))
    return [p for p in params if p and p != "/" and p != "*"]


def _clean_param_name(token: str) -> str:
    """Clean a single parameter declaration token into its bare identifier.

    Args:
        token: A single parameter segment from a signature string.

    Returns:
        The bare parameter name without stars, type annotations, or default values.
    """
    base = token.split(":", 1)[0].split("=", 1)[0].strip()
    return re.sub(r"^\*+", "", base)


def check_api_parity(snapshot_path: str = DEFAULT_CACHED_CHEX_SNAPSHOT) -> tuple[int, list[str]]:
    """Run API parity validation exclusively against ml-ecosystem-snapshots v0.0.11 (chex_v0.1.92.json).

    Args:
        snapshot_path: Path to ``chex_v0.1.92.json`` resolved via ``ml_ecosystem_snapshots``.

    Returns:
        Tuple of (verified_minimum_symbol_count, error_messages_list).
    """
    proven = load_proven_chex_snapshot(snapshot_path)
    assert proven is not None, f"Snapshot file not found at {snapshot_path}"

    zero_chex_members = dict(inspect.getmembers(zero_chex))
    zero_chex_all = set(zero_chex.__all__)

    for submod_rel in REQUIRED_SUBMODULES:
        full_mod_name = f"zero_chex.{submod_rel}"
        mod = importlib.import_module(full_mod_name)
        assert inspect.getdoc(mod), f"Submodule {full_mod_name} is missing a module docstring."

    canonical_names = {spec.name for spec in CANONICAL_CHEX_OPS}
    snapshot_names = extract_proven_chex_snapshot_names(snapshot_path)
    catalog_names = load_chex_catalog_names()

    assert MERGED_WAVE05_CHEX_SYMBOLS <= snapshot_names, (
        f"Missing Wave 05 merged Chex symbols: {sorted(MERGED_WAVE05_CHEX_SYMBOLS - snapshot_names)}"
    )
    assert len(snapshot_names | catalog_names) >= 95, (
        f"Expected >= 95 combined Chex snapshot + catalog symbols, got {len(snapshot_names | catalog_names)}"
    )

    required_minimum_symbols = canonical_names | snapshot_names
    missing_in_zero = required_minimum_symbols - zero_chex_all
    assert not missing_in_zero, f"Missing minimum required symbols in zero_chex.__all__: {sorted(missing_in_zero)}"

    for cls_name, field_names in REQUIRED_CLASS_FIELDS.items():
        cls_obj = zero_chex_members[cls_name]
        static_members = {member_name for member_name, _ in inspect.getmembers(cls_obj)}
        for field_name in field_names:
            assert field_name in static_members, f"Class {cls_name} is missing required field/attribute '{field_name}'"

    for _cat_name, refs in proven.hydrated_categories:
        for ref in refs:
            if "." not in ref.api_path:
                continue
            name = ref.api_path.split(".", 1)[1]
            obj = zero_chex_members[name]
            if ref.kind == "function" and inspect.isfunction(obj):
                assert inspect.getdoc(obj), f"Function {name} is missing a docstring"

    init_src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src", "zero_chex", "__init__.py"))
    with open(init_src_path, encoding="utf-8") as src_handle:
        init_source = src_handle.read()
    audit_res = audit_module_sources({"zero_chex": init_source}, proven)
    assert not isinstance(audit_res, Invalid), (
        f"audit_module_sources failed: {format_snapshot_error(audit_res.errors.head)}"
    )

    return len(required_minimum_symbols), []


def main() -> None:
    """Execute API parity validation and exit with status 0 on success."""
    count, errors = check_api_parity()
    assert not errors, f"API Parity Check Failed: {errors}"
    print(f"API Parity Check Passed! ({count} minimum symbols verified across {len(REQUIRED_SUBMODULES)} submodules)")


if __name__ == "__main__":
    main()
