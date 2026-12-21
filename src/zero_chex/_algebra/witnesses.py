"""Explicit Tier-0 typeclass witnesses, monoidal PyTree folds, and ProvenGraph IR verification for zero-chex."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from ml_switcheroo_ir import (
    ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    AcyclicAndSchemaPhase,
    AcyclicSchemaShardingPhase,
    AcyclicSortedPhase,
    FrozenLogicalGraph,
    GraphCycleDiagnosticError,
    LogicalGraph,
    ProvenGraph,
    SchemaValidationBatchError,
    ShardingValidationBatchError,
    freeze_graph,
    prove_acyclic_sorted,
    upgrade_to_schema_valid,
    upgrade_to_sharding_valid,
)
from ml_switcheroo_types import (
    BOOL_ALL_MONOID,
    BOOL_ANY_MONOID,
    FLOAT_EQ,
    FLOAT_HASH,
    FLOAT_ORD,
    INT_EQ,
    INT_HASH,
    INT_ORD,
    STR_EQ,
    STR_HASH,
    STR_ORD,
    TREE_DEF_EQ,
    TREE_DEF_HASH,
    TREE_DEF_PRETTY,
    DeviceType,
    Eq,
    Err,
    HashableWitness,
    Invalid,
    Monoid,
    NodeId,
    Ok,
    Ord,
    Ordering,
    Pretty,
    PyTreeNodeTypeclass,
    Result,
    TreeDef,
    contramap_hash,
    contramap_ord,
    frozenset_union_monoid,
    lexical_pair_ord,
    pair_hash_witness,
    parse_device_spec,
    tuple_eq,
    tuple_monoid,
    tuple_ord,
)
from ml_switcheroo_types.device import (
    DEVICE_EQ as TIER0_DEVICE_EQ,
)
from ml_switcheroo_types.device import (
    DEVICE_HASH as TIER0_DEVICE_HASH,
)
from ml_switcheroo_types.device import (
    DEVICE_ORD as TIER0_DEVICE_ORD,
)
from ml_switcheroo_types.device import (
    DEVICE_PRETTY as TIER0_DEVICE_PRETTY,
)
from ml_switcheroo_types.device import (
    Device as Tier0Device,
)

from zero_chex._algebra.errors import IrUpstreamDomainFault, ZeroChexDomainError
from zero_chex.types import Device, PyTreeDef, ZeroArray

_T = TypeVar("_T")
_M = TypeVar("_M")

_DEVICE_PAIR_ORD: Ord[tuple[str, int]] = lexical_pair_ord(STR_ORD, INT_ORD)
_DEVICE_PAIR_HASH: HashableWitness[tuple[str, int]] = pair_hash_witness(STR_HASH, INT_HASH)


def _device_key(dev: Device) -> tuple[str, int]:
    """Project a ``zero_chex.Device`` through its Tier-0 ``Device`` backing into ``(platform, id)``.

    Args:
        dev: ``zero_chex.Device`` descriptor.

    Returns:
        Normalized ``(platform, id)`` pair.
    """
    tier0 = dev.to_tier0_device()
    if tier0 is not None:
        return (tier0.device_type.value, tier0.index)
    return (dev.platform, dev.id)


DEVICE_ORD: Ord[Device] = contramap_ord(_DEVICE_PAIR_ORD, _device_key)
DEVICE_EQ: Eq[Device] = DEVICE_ORD.eq_witness
DEVICE_HASH: HashableWitness[Device] = contramap_hash(_DEVICE_PAIR_HASH, _device_key)
DEVICE_PRETTY: Pretty[Device] = Pretty(render=repr)

ZERO_ARRAY_EQ: Eq[ZeroArray] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_ARRAY_HASH: HashableWitness[ZeroArray] = HashableWitness(
    eq_witness=ZERO_ARRAY_EQ,
    hash_value=hash,
)
ZERO_ARRAY_PRETTY: Pretty[ZeroArray] = Pretty(render=repr)

PYTREE_DEF_EQ: Eq[PyTreeDef] = Eq(
    eq=lambda lhs, rhs: lhs.matches_tree_def(rhs) and lhs == rhs,
)
PYTREE_DEF_HASH: HashableWitness[PyTreeDef] = HashableWitness(
    eq_witness=PYTREE_DEF_EQ,
    hash_value=lambda tdef: hash((TREE_DEF_HASH.hash_value(tdef.to_tree_def()), tdef)),
)
PYTREE_DEF_PRETTY: Pretty[PyTreeDef] = Pretty(render=repr)

CHEXIFY_CHECKS_MONOID: Monoid[frozenset[str]] = frozenset_union_monoid()

CHEXIFY_MESSAGES_MONOID: Monoid[tuple[str, ...]] = tuple_monoid()


def pytree_fold_map(
    leaves: Sequence[_T],
    monoid: Monoid[_M],
    project: Callable[[_T], _M],
) -> _M:
    """Fold a sequence of flattened PyTree leaves through a ``Monoid[_M]`` witness.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        monoid: Target ``Monoid[_M]`` algebraic dictionary.
        project: Projection mapping each leaf ``_T`` into ``_M``.

    Returns:
        Accumulated monoidal value across all leaves (``monoid.empty()`` when ``leaves`` is empty).
    """
    return monoid.mconcat(project(leaf) for leaf in leaves)


def pytree_leaves_all(
    leaves: Sequence[_T],
    predicate: Callable[[_T], bool],
) -> bool:
    """Evaluate universal quantification across ``leaves`` via ``BOOL_ALL_MONOID``.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        predicate: Boolean predicate evaluated on each leaf.

    Returns:
        ``True`` if ``predicate(leaf)`` holds for every leaf, ``False`` otherwise.
    """
    return pytree_fold_map(leaves, BOOL_ALL_MONOID, predicate)


def pytree_leaves_any(
    leaves: Sequence[_T],
    predicate: Callable[[_T], bool],
) -> bool:
    """Evaluate existential quantification across ``leaves`` via ``BOOL_ANY_MONOID``.

    Args:
        leaves: Ordered sequence of flattened PyTree leaf values.
        predicate: Boolean predicate evaluated on each leaf.

    Returns:
        ``True`` if ``predicate(leaf)`` holds for at least one leaf, ``False`` otherwise.
    """
    return pytree_fold_map(leaves, BOOL_ANY_MONOID, predicate)


def prove_chex_graph_acyclic(
    graph: LogicalGraph,
) -> Result[ZeroChexDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Prove that ``graph`` is a topologically sorted DAG, returning ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        graph: Candidate ``LogicalGraph`` to prove acyclic.

    Returns:
        ``Ok(ProvenGraph[AcyclicSortedPhase])`` or ``Err(IrUpstreamDomainFault)``.
    """
    acyclic_res = prove_acyclic_sorted(graph)
    if isinstance(acyclic_res, Err):
        cycle_nodes = tuple(NodeId(nid) for nid in graph.nodes)
        return Err(
            IrUpstreamDomainFault(
                GraphCycleDiagnosticError(
                    cycle_nodes=cycle_nodes,
                    message=str(acyclic_res.error),
                )
            )
        )
    return Ok(acyclic_res.value)


def optimize_proven_chex_graph(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> ProvenGraph[AcyclicSortedPhase]:
    """Apply ``ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`` (shape/const prop + CSE + DCE) to ``proven``.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        Optimized ``ProvenGraph[AcyclicSortedPhase]`` witness.
    """
    return ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE.apply_acyclic(proven)


def upgrade_chex_graph_schema(
    proven: ProvenGraph[AcyclicSortedPhase],
) -> Result[ZeroChexDomainError, ProvenGraph[AcyclicAndSchemaPhase]]:
    """Upgrade ``ProvenGraph[AcyclicSortedPhase]`` to cumulative ``ProvenGraph[AcyclicAndSchemaPhase]``.

    Args:
        proven: Acyclic topologically sorted graph proof witness.

    Returns:
        ``Ok(ProvenGraph[AcyclicAndSchemaPhase])`` or ``Err(IrUpstreamDomainFault)``.
    """
    schema_val = upgrade_to_schema_valid(proven)
    if isinstance(schema_val, Invalid):
        return Err(IrUpstreamDomainFault(SchemaValidationBatchError(diagnostics=schema_val.errors)))
    return Ok(schema_val.value)


def upgrade_chex_graph_sharding(
    proven: ProvenGraph[AcyclicAndSchemaPhase],
) -> Result[ZeroChexDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Upgrade ``ProvenGraph[AcyclicAndSchemaPhase]`` to cumulative ``ProvenGraph[AcyclicSchemaShardingPhase]``.

    Args:
        proven: Acyclic and schema-valid graph proof witness.

    Returns:
        ``Ok(ProvenGraph[AcyclicSchemaShardingPhase])`` or ``Err(IrUpstreamDomainFault)``.
    """
    sharding_val = upgrade_to_sharding_valid(proven)
    if isinstance(sharding_val, Invalid):
        return Err(IrUpstreamDomainFault(ShardingValidationBatchError(diagnostics=sharding_val.errors)))
    return Ok(sharding_val.value)


def compile_verified_chex_graph(
    graph: LogicalGraph,
) -> Result[ZeroChexDomainError, ProvenGraph[AcyclicSchemaShardingPhase]]:
    """Execute acyclic proof, canonical optimization, schema validation, and sharding validation.

    Args:
        graph: Candidate ``LogicalGraph`` to verify and optimize.

    Returns:
        ``Ok(ProvenGraph[AcyclicSchemaShardingPhase])`` or ``Err(ZeroChexDomainError)``.
    """
    acyclic_res = prove_chex_graph_acyclic(graph)
    if isinstance(acyclic_res, Err):
        return acyclic_res
    optimized = optimize_proven_chex_graph(acyclic_res.value)
    schema_res = upgrade_chex_graph_schema(optimized)
    if isinstance(schema_res, Err):
        return schema_res
    return upgrade_chex_graph_sharding(schema_res.value)


def freeze_chex_graph(graph: LogicalGraph) -> FrozenLogicalGraph:
    """Freeze a mutable ``LogicalGraph`` into an immutable, hashable ``FrozenLogicalGraph``.

    Args:
        graph: Mutable ``LogicalGraph`` instance.

    Returns:
        Immutable ``FrozenLogicalGraph`` supporting ``FROZEN_LOGICAL_GRAPH_EQ`` and ``FROZEN_LOGICAL_GRAPH_HASH``.
    """
    return freeze_graph(graph)


__all__ = [
    "AcyclicAndSchemaPhase",
    "AcyclicSchemaShardingPhase",
    "AcyclicSortedPhase",
    "BOOL_ALL_MONOID",
    "BOOL_ANY_MONOID",
    "CHEXIFY_CHECKS_MONOID",
    "CHEXIFY_MESSAGES_MONOID",
    "DEVICE_EQ",
    "DEVICE_HASH",
    "DEVICE_ORD",
    "DEVICE_PRETTY",
    "DeviceType",
    "FLOAT_EQ",
    "FLOAT_HASH",
    "FLOAT_ORD",
    "FROZEN_LOGICAL_GRAPH_EQ",
    "FROZEN_LOGICAL_GRAPH_HASH",
    "FrozenLogicalGraph",
    "INT_EQ",
    "INT_HASH",
    "INT_ORD",
    "Ordering",
    "PYTREE_DEF_EQ",
    "PYTREE_DEF_HASH",
    "PYTREE_DEF_PRETTY",
    "ProvenGraph",
    "PyTreeNodeTypeclass",
    "STR_EQ",
    "STR_HASH",
    "STR_ORD",
    "TIER0_DEVICE_EQ",
    "TIER0_DEVICE_HASH",
    "TIER0_DEVICE_ORD",
    "TIER0_DEVICE_PRETTY",
    "TREE_DEF_EQ",
    "TREE_DEF_HASH",
    "TREE_DEF_PRETTY",
    "Tier0Device",
    "TreeDef",
    "ZERO_ARRAY_EQ",
    "ZERO_ARRAY_HASH",
    "ZERO_ARRAY_PRETTY",
    "compile_verified_chex_graph",
    "freeze_chex_graph",
    "optimize_proven_chex_graph",
    "parse_device_spec",
    "prove_chex_graph_acyclic",
    "pytree_fold_map",
    "pytree_leaves_all",
    "pytree_leaves_any",
    "tuple_eq",
    "tuple_ord",
    "upgrade_chex_graph_schema",
    "upgrade_chex_graph_sharding",
]
