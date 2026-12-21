"""Pure-Python PyTree traversal, flattening, and custom node registration utilities."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Protocol, TypeAlias, TypeGuard, TypeVar

import zero_jax.tree_util as jax_tree_util
from ml_switcheroo_ir import LogicalNode
from ml_switcheroo_types import AuxData, PyTreeNodeTypeclass, SymInt, SymNode, TensorSpec
from typing_extensions import TypeIs

from zero_chex._algebra.witnesses import pytree_leaves_all
from zero_chex._src.asserts_internal import extract_flat_scalars as _extract_flat_scalars
from zero_chex.types import (
    ArrayMetadataDescriptorProtocol,
    ArrayProtocol,
    CustomNodeType,
    DataclassInstanceProtocol,
    DeviceProtocol,
    DevicesMethodProtocol,
    DictKey,
    DTypeAttrProtocol,
    LeafValue,
    MappableDataclassProtocol,
    MetadataArrayProtocol,
    NamedTuplePyTreeProtocol,
    NestedToListArrayProtocol,
    ProxyTensor,
    PyTree,
    PyTreeDef,
    ShapeOnlyProtocol,
    ShardingAttrProtocol,
    StateMappingProtocol,
    TaylorScalarProtocol,
    VariableLeafProtocol,
)

CustomDataclassInstance: TypeAlias = MappableDataclassProtocol | DataclassInstanceProtocol
CustomDataclassType: TypeAlias = type[MappableDataclassProtocol] | type[DataclassInstanceProtocol]
FlattenFn: TypeAlias = Callable[[CustomDataclassInstance], tuple[tuple[PyTree, ...], tuple[str, ...]]]
UnflattenFn: TypeAlias = Callable[[tuple[str, ...], Sequence[PyTree]], PyTree]
FlattenWithAuxFn: TypeAlias = Callable[[CustomDataclassInstance], tuple[tuple[PyTree, ...], tuple[str, ...], PyTree]]
UnflattenWithAuxFn: TypeAlias = Callable[[tuple[str, ...], PyTree, Sequence[PyTree]], PyTree]


class TreeMapCallable(Protocol):
    """Protocol for callables passed to tree_map."""

    def __call__(self, *leaves: LeafValue) -> LeafValue:
        """Transform one or more corresponding PyTree leaf values.

        Args:
            *leaves: Corresponding leaf values across input PyTrees.

        Returns:
            Transformed leaf value.
        """
        ...


TCls = TypeVar("TCls")
_CUSTOM_PYTREE_NODES: dict[CustomDataclassType, tuple[FlattenFn, UnflattenFn]] = {}
_CUSTOM_PYTREE_WITNESSES: dict[CustomDataclassType, PyTreeNodeTypeclass[CustomDataclassInstance, PyTree]] = {}


def get_registered_pytree_witness(
    cls: CustomDataclassType,
) -> PyTreeNodeTypeclass[CustomDataclassInstance, PyTree] | None:
    """Return the Tier-0 ``PyTreeNodeTypeclass`` witness registered for ``cls``, if present.

    Args:
        cls: Custom dataclass type to look up.

    Returns:
        Registered ``PyTreeNodeTypeclass`` witness or ``None``.
    """
    return _CUSTOM_PYTREE_WITNESSES.get(cls)


def _is_registered_custom_node_cls(cls: type) -> bool:
    """Check whether a class is registered in zero_chex or zero_jax.tree_util PyTree registries.

    Args:
        cls: Class type to check.

    Returns:
        True if registered in _CUSTOM_PYTREE_NODES or zero_jax.tree_util registries.
    """
    return (
        cls in _CUSTOM_PYTREE_NODES
        or cls in jax_tree_util._pytree_with_keys_registry
        or cls in jax_tree_util._pytree_registry
    )


def register_custom_pytree_node(
    cls: CustomDataclassType,
    flatten_fn: FlattenFn,
    unflatten_fn: UnflattenFn,
) -> None:
    """Register a custom dataclass type for PyTree traversal in zero_chex and zero_jax.

    Args:
        cls: The class type to register as an internal PyTree container node.
        flatten_fn: Callable extracting child values and field names from an instance.
        unflatten_fn: Callable reconstructing an instance from field names and child values.
    """
    _CUSTOM_PYTREE_NODES[cls] = (flatten_fn, unflatten_fn)

    def _witness_flatten(instance: CustomDataclassInstance) -> tuple[Sequence[PyTree], AuxData]:
        """Adapt ``flatten_fn`` into Tier-0 ``PyTreeNodeTypeclass.flatten_fn`` signature.

        Args:
            instance: Custom dataclass instance to flatten.

        Returns:
            Tuple of child PyTrees and static field-name tuple ``AuxData``.
        """
        children, field_names = flatten_fn(instance)
        return children, field_names

    def _witness_unflatten(aux: AuxData, children: Sequence[PyTree]) -> CustomDataclassInstance:
        """Adapt ``unflatten_fn`` into Tier-0 ``PyTreeNodeTypeclass.unflatten_fn`` signature.

        Args:
            aux: Field-name tuple ``AuxData``.
            children: Sequence of reconstructed child PyTrees.

        Returns:
            Reconstructed custom dataclass instance.
        """
        field_tuple = tuple(str(k) for k in aux) if isinstance(aux, tuple) else ()
        rebuilt = unflatten_fn(field_tuple, children)
        if isinstance(rebuilt, (MappableDataclassProtocol, DataclassInstanceProtocol)):
            return rebuilt
        raise TypeError(f"Unflatten for {cls} did not return a CustomDataclassInstance")

    _CUSTOM_PYTREE_WITNESSES[cls] = PyTreeNodeTypeclass(
        node_type=cls,
        flatten_fn=_witness_flatten,
        unflatten_fn=_witness_unflatten,
    )
    jax_tree_util.register_dataclass(cls)


def _lookup_custom_pytree_node(
    cls: CustomDataclassType,
) -> tuple[FlattenWithAuxFn, UnflattenWithAuxFn] | None:
    """Look up registered custom PyTree flatten and unflatten functions by class reference.

    Delegates to zero_jax.tree_util registries when a class is registered directly in zero_jax,
    threading auxiliary metadata purely through PyTreeDef.aux_data without global mutable caches.

    Args:
        cls: The class type to look up.

    Returns:
        Tuple of (flatten_with_aux_fn, unflatten_with_aux_fn) if registered, or None.
    """
    if cls in _CUSTOM_PYTREE_NODES:
        local_flat, local_unflat = _CUSTOM_PYTREE_NODES[cls]

        def _local_flat_adapter(obj: CustomDataclassInstance) -> tuple[tuple[PyTree, ...], tuple[str, ...], PyTree]:
            """Adapt local FlattenFn to include a None auxiliary payload.

            Args:
                obj: Custom dataclass instance to flatten.

            Returns:
                Tuple of (child_values, field_keys, None).
            """
            vals, keys = local_flat(obj)
            return vals, keys, None

        def _local_unflat_adapter(keys: tuple[str, ...], aux: PyTree, children: Sequence[PyTree]) -> PyTree:
            """Adapt local UnflattenFn ignoring unused auxiliary payload.

            Args:
                keys: Child field names.
                aux: Unused auxiliary payload.
                children: Sequence of reconstructed child values.

            Returns:
                Reconstructed custom dataclass instance.
            """
            _ = aux
            return local_unflat(keys, children)

        return _local_flat_adapter, _local_unflat_adapter
    if cls in jax_tree_util._pytree_with_keys_registry:
        jax_fwk, jax_unflat = jax_tree_util._pytree_with_keys_registry[cls]

        def _fwk_adapter(obj: CustomDataclassInstance) -> tuple[tuple[PyTree, ...], tuple[str, ...], PyTree]:
            """Adapt zero_jax flatten_with_keys to pure FlattenWithAuxFn signature.

            Args:
                obj: Custom node instance to flatten.

            Returns:
                Tuple of (child_values, child_keys, aux).
            """
            keyed_children, aux = jax_fwk(obj)
            vals_list: list[PyTree] = []
            keys_list: list[str] = []
            for entry in keyed_children:
                if not isinstance(entry, tuple) or len(entry) != 2:
                    raise TypeError("Expected (key, child) 2-tuple from flatten_with_keys.")
                raw_k, raw_child = entry
                keys_list.append(str(raw_k.name) if isinstance(raw_k, jax_tree_util.GetAttrKey) else str(raw_k))
                vals_list.append(raw_child)
            return tuple(vals_list), tuple(keys_list), aux

        def _ufwk_adapter(keys: tuple[str, ...], aux: PyTree, children: Sequence[PyTree]) -> PyTree:
            """Adapt zero_jax unflatten_func to pure UnflattenWithAuxFn signature.

            Args:
                keys: Child key names.
                aux: Auxiliary payload stored on PyTreeDef.aux_data.
                children: Sequence of child values.

            Returns:
                Reconstructed custom node instance.
            """
            _ = keys
            return jax_unflat(aux, list(children))

        return _fwk_adapter, _ufwk_adapter
    if cls in jax_tree_util._pytree_registry:
        jax_flat, jax_unflat = jax_tree_util._pytree_registry[cls]

        def _flat_adapter(obj: CustomDataclassInstance) -> tuple[tuple[PyTree, ...], tuple[str, ...], PyTree]:
            """Adapt zero_jax flatten_func to pure FlattenWithAuxFn signature.

            Args:
                obj: Custom node instance to flatten.

            Returns:
                Tuple of (child_values, positional_keys, aux).
            """
            children_iter, aux = jax_flat(obj)
            vals = tuple(children_iter)
            keys = tuple(str(i) for i in range(len(vals)))
            return vals, keys, aux

        def _uflat_adapter(keys: tuple[str, ...], aux: PyTree, children: Sequence[PyTree]) -> PyTree:
            """Adapt zero_jax unflatten_func to pure UnflattenWithAuxFn signature.

            Args:
                keys: Positional key names.
                aux: Auxiliary payload stored on PyTreeDef.aux_data.
                children: Sequence of child values.

            Returns:
                Reconstructed custom node instance.
            """
            _ = keys
            return jax_unflat(aux, list(children))

        return _flat_adapter, _uflat_adapter
    return None


def _is_custom_dataclass_cls(
    cls: type[MappableDataclassProtocol] | type[DataclassInstanceProtocol] | type[StateMappingProtocol],
) -> TypeIs[CustomDataclassType]:
    """Check whether a custom container class is a MappableDataclassProtocol or DataclassInstanceProtocol.

    Args:
        cls: Custom container class type.

    Returns:
        True if cls is a MappableDataclassProtocol or registered DataclassInstanceProtocol type.
    """
    return (
        issubclass(cls, MappableDataclassProtocol)
        or dataclasses.is_dataclass(cls)
        or _is_registered_custom_node_cls(cls)
    )


def _is_namedtuple_cls(
    cls: CustomNodeType,
) -> TypeIs[type[NamedTuplePyTreeProtocol]]:
    """Check whether a custom container class is a NamedTuplePyTreeProtocol subclass.

    Args:
        cls: Custom container class type.

    Returns:
        True if cls is a tuple/NamedTuplePyTreeProtocol type.
    """
    return issubclass(cls, tuple)


def _is_leaf_value(node: PyTree) -> TypeGuard[LeafValue]:
    """Determine whether a node is a terminal PyTree leaf.

    Args:
        node: The PyTree element to inspect.

    Returns:
        True if node is a leaf value rather than a traversable container.
    """
    if isinstance(node, MappableDataclassProtocol) or _is_registered_custom_node_cls(type(node)):
        return False
    if isinstance(node, MetadataArrayProtocol) and isinstance(node.metadata, ArrayMetadataDescriptorProtocol):
        return True
    if isinstance(
        node,
        (
            ArrayProtocol,
            ProxyTensor,
            NestedToListArrayProtocol,
            ArrayMetadataDescriptorProtocol,
            VariableLeafProtocol,
            TensorSpec,
            LogicalNode,
        ),
    ):
        return True
    if isinstance(node, (list, tuple, Mapping, NamedTuplePyTreeProtocol, StateMappingProtocol)):
        return False
    return isinstance(
        node,
        (
            int,
            float,
            complex,
            bool,
            str,
            type(None),
            SymInt,
            SymNode,
            ShapeOnlyProtocol,
            DeviceProtocol,
            DevicesMethodProtocol,
            ShardingAttrProtocol,
            DTypeAttrProtocol,
            DataclassInstanceProtocol,
            TaylorScalarProtocol,
        ),
    )


def _normalize_dict_key(k: DictKey) -> DictKey:
    """Validate and return a dictionary key for PyTreeDef storage.

    Args:
        k: Dictionary key from a mapping node.

    Returns:
        The preserved dictionary key.
    """
    return k


def tree_flatten_with_path(
    tree: PyTree,
) -> tuple[list[tuple[tuple[DictKey, ...], LeafValue]], PyTreeDef]:
    """Flatten a PyTree into a list of (path, leaf) pairs and a PyTreeDef structure.

    Args:
        tree: The nested PyTree structure to flatten.

    Returns:
        A tuple containing:
            - A list of (key_path_tuple, leaf_value) pairs.
            - The PyTreeDef structural descriptor.
    """
    leaves_with_paths: list[tuple[tuple[DictKey, ...], LeafValue]] = []

    def _visit(node: PyTree, path: tuple[DictKey, ...]) -> PyTreeDef:
        """Recursively visit a PyTree node and collect path-annotated leaves.

        Args:
            node: Current subtree or leaf node.
            path: Accumulated key/index path from the root.

        Returns:
            PyTreeDef describing the visited subtree.
        """
        custom_entry = (
            _lookup_custom_pytree_node(type(node))
            if isinstance(node, (MappableDataclassProtocol, DataclassInstanceProtocol))
            and _is_registered_custom_node_cls(type(node))
            else None
        )
        if custom_entry is not None and isinstance(node, (MappableDataclassProtocol, DataclassInstanceProtocol)):
            flatten_fn, _ = custom_entry
            children_vals, field_names, aux_val = flatten_fn(node)
            child_defs = tuple(
                _visit(child_val, path + (field_name,))
                for field_name, child_val in zip(field_names, children_vals, strict=False)
            )
            return PyTreeDef(
                node_type="custom",
                keys=field_names,
                children=child_defs,
                custom_cls=type(node),
                aux_data=aux_val,
            )
        if isinstance(node, MappableDataclassProtocol):
            field_names = node.chex_mappable_fields()
            children_vals = node.chex_field_values()
            child_defs = tuple(
                _visit(child_val, path + (field_name,))
                for field_name, child_val in zip(field_names, children_vals, strict=False)
            )
            return PyTreeDef(
                node_type="custom",
                keys=field_names,
                children=child_defs,
                custom_cls=type(node),
                aux_data=None,
            )

        if not _is_leaf_value(node):
            if isinstance(node, NamedTuplePyTreeProtocol):
                nt_cls = type(node)
                nt_fields = tuple(node._fields)
                nt_values = tuple(node)
                child_defs = tuple(
                    _visit(child_val, path + (field_name,))
                    for field_name, child_val in zip(nt_fields, nt_values, strict=False)
                )
                return PyTreeDef(
                    node_type="namedtuple",
                    keys=nt_fields,
                    children=child_defs,
                    custom_cls=nt_cls,
                )
            if isinstance(node, StateMappingProtocol) and type(node).__name__ != "dict":
                map_cls = type(node)
                ordered_keys: tuple[DictKey, ...] = tuple(_normalize_dict_key(k) for k in node.keys())
                child_defs = tuple(_visit(node[str(k)], path + (k,)) for k in ordered_keys)
                return PyTreeDef(
                    node_type="state_mapping",
                    keys=ordered_keys,
                    children=child_defs,
                    custom_cls=map_cls,
                )
            if isinstance(node, Mapping):
                sorted_items = sorted(node.items(), key=lambda item: (str(type(item[0])), str(item[0])))
                sorted_keys: tuple[DictKey, ...] = tuple(_normalize_dict_key(k) for k, _ in sorted_items)
                child_defs = tuple(_visit(v, path + (_normalize_dict_key(k),)) for k, v in sorted_items)
                return PyTreeDef(node_type="dict", keys=sorted_keys, children=child_defs)
            if isinstance(node, list):
                child_defs = tuple(_visit(item, path + (idx,)) for idx, item in enumerate(node))
                return PyTreeDef(
                    node_type="list",
                    keys=tuple(range(len(node))),
                    children=child_defs,
                )
            if isinstance(node, tuple):
                child_defs = tuple(_visit(item, path + (idx,)) for idx, item in enumerate(node))
                return PyTreeDef(
                    node_type="tuple",
                    keys=tuple(range(len(node))),
                    children=child_defs,
                )

        if _is_leaf_value(node):
            leaves_with_paths.append((path, node))
        return PyTreeDef(node_type="leaf")

    treedef = _visit(tree, ())
    return leaves_with_paths, treedef


def tree_flatten(tree: PyTree) -> tuple[list[LeafValue], PyTreeDef]:
    """Flatten a PyTree into a list of leaves and a PyTreeDef structure.

    Args:
        tree: The nested PyTree structure to flatten.

    Returns:
        A tuple of (leaves_list, PyTreeDef).
    """
    path_leaves, treedef = tree_flatten_with_path(tree)
    return [leaf for _, leaf in path_leaves], treedef


def tree_leaves(tree: PyTree) -> list[LeafValue]:
    """Extract all leaves from a PyTree in deterministic traversal order.

    Args:
        tree: The PyTree structure to extract leaves from.

    Returns:
        A list of leaf values.
    """
    leaves, _ = tree_flatten(tree)
    return leaves


def tree_structure(tree: PyTree) -> PyTreeDef:
    """Compute the structural PyTreeDef descriptor for a PyTree.

    Args:
        tree: The PyTree structure to inspect.

    Returns:
        The PyTreeDef representing the container hierarchy of tree.
    """
    _, treedef = tree_flatten(tree)
    return treedef


def tree_unflatten(treedef: PyTreeDef, leaves: Iterable[LeafValue]) -> PyTree:
    """Reconstruct a PyTree from a PyTreeDef and an iterable of leaves.

    Args:
        treedef: Structural PyTreeDef descriptor.
        leaves: Sequence or iterable of leaf values.

    Returns:
        Reconstructed PyTree matching treedef.

    Raises:
        ValueError: If leaf count does not match treedef.num_leaves or node_type is unknown.
    """
    leaf_list = list(leaves)
    if len(leaf_list) != treedef.num_leaves:
        raise ValueError(
            f"Too {'few' if len(leaf_list) < treedef.num_leaves else 'many'} leaves for PyTreeDef: "
            f"expected {treedef.num_leaves}, got {len(leaf_list)}."
        )
    leaf_iter: Iterator[LeafValue] = iter(leaf_list)

    def _build(current_def: PyTreeDef) -> PyTree:
        """Recursively reconstruct a subtree from a PyTreeDef node.

        Args:
            current_def: Current PyTreeDef node.

        Returns:
            Reconstructed subtree or leaf value.

        Raises:
            ValueError: If current_def.node_type is unrecognized.
        """
        if current_def.node_type == "leaf":
            return next(leaf_iter)
        built_children = tuple(_build(child) for child in current_def.children)
        if current_def.node_type == "list":
            return list(built_children)
        if current_def.node_type == "tuple":
            return built_children
        if current_def.node_type == "dict":
            return dict(zip(current_def.keys, built_children, strict=False))
        if current_def.node_type in ("namedtuple", "state_mapping", "custom") and current_def.custom_cls is not None:
            custom_cls = current_def.custom_cls
            if _is_namedtuple_cls(custom_cls):
                return custom_cls(*built_children)
            if _is_custom_dataclass_cls(custom_cls):
                custom_entry = _lookup_custom_pytree_node(custom_cls)
                if custom_entry is not None:
                    _, unflatten_fn = custom_entry
                    str_keys = tuple(str(k) for k in current_def.keys)
                    return unflatten_fn(str_keys, current_def.aux_data, built_children)
                kwargs = {str(k): child_val for k, child_val in zip(current_def.keys, built_children, strict=False)}
                return custom_cls(**kwargs)
            return custom_cls(
                {str(k): child_val for k, child_val in zip(current_def.keys, built_children, strict=False)}
            )
        raise ValueError(f"Unknown PyTreeDef node_type: {current_def.node_type!r}")

    return _build(treedef)


def tree_map(
    fn: TreeMapCallable,
    tree: PyTree,
    *rest: PyTree,
) -> PyTree:
    """Map a function over all corresponding leaves of one or more PyTrees.

    Args:
        fn: Callable applied to each leaf (or tuple of leaves across trees).
        tree: Primary PyTree determining structure.
        *rest: Additional PyTrees with identical structure.

    Returns:
        A new PyTree with the same structure as tree and transformed leaves.

    Raises:
        ValueError: If any secondary PyTree in rest has a different structure than tree.
    """
    leaves0, treedef = tree_flatten(tree)
    if not rest:
        mapped_leaves = [fn(leaf) for leaf in leaves0]
    else:
        rest_leaves: list[list[LeafValue]] = []
        for other in rest:
            other_l, other_def = tree_flatten(other)
            if other_def != treedef:
                raise ValueError(f"PyTree structure mismatch in tree_map: expected {treedef!r}, got {other_def!r}.")
            rest_leaves.append(other_l)
        mapped_leaves = [fn(*leaf_group) for leaf_group in zip(leaves0, *rest_leaves, strict=False)]
    return tree_unflatten(treedef, mapped_leaves)


def _leaf_is_truthy(leaf: LeafValue) -> bool:
    """Evaluate truthiness of a single PyTree leaf or inner Variable value.

    Args:
        leaf: Single PyTree leaf value.

    Returns:
        True if the leaf (or every scalar in an array leaf) is truthy.
    """
    inner = leaf.value if isinstance(leaf, VariableLeafProtocol) else leaf
    if isinstance(inner, (ArrayProtocol, NestedToListArrayProtocol)):
        return all(bool(x) for x in _extract_flat_scalars(inner))
    return bool(inner)


def tree_all(tree: PyTree) -> bool:
    """Return True if all leaves in tree evaluate to truthy booleans.

    Args:
        tree: The PyTree whose leaves are tested for truthiness.

    Returns:
        True if every leaf is truthy, False otherwise.
    """
    return pytree_leaves_all(tree_leaves(tree), _leaf_is_truthy)


__all__ = [
    "FlattenFn",
    "TreeMapCallable",
    "UnflattenFn",
    "register_custom_pytree_node",
    "tree_all",
    "tree_flatten",
    "tree_flatten_with_path",
    "tree_leaves",
    "tree_map",
    "tree_structure",
    "tree_unflatten",
]
