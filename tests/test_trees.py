"""Tests for PyTree structural and leaf value assertions."""

from __future__ import annotations

import dataclasses as std_dc
import pathlib
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import pytest
import zero_jax.numpy as jnp
import zero_jax.tree_util as jax_tree_util
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig, ensure_tensor
from ml_switcheroo_ir import DType, LogicalMesh, PartitionSpec
from zero_jax._types import PyTree as JaxPyTree
from zero_jax.sharding import Mesh, NamedSharding

from zero_chex import (
    Device,
    assert_tree_all_finite,
    assert_tree_has_only_ndarrays,
    assert_tree_is_on_device,
    assert_tree_is_on_host,
    assert_tree_is_sharded,
    assert_tree_no_nans,
    assert_tree_no_nones,
    assert_tree_shape,
    assert_tree_shape_prefix,
    assert_tree_shape_suffix,
    assert_trees_all_close,
    assert_trees_all_close_ulp,
    assert_trees_all_equal,
    assert_trees_all_equal_comparator,
    assert_trees_all_equal_dtypes,
    assert_trees_all_equal_shapes,
    assert_trees_all_equal_shapes_and_dtypes,
    assert_trees_all_equal_sizes,
    assert_trees_all_equal_structs,
    assert_trees_all_finite,
    dataclass,
)
from zero_chex._src.asserts_internal import format_tree_path
from zero_chex._src.tree_util import (
    _is_leaf_value,
    tree_all,
    tree_flatten,
    tree_flatten_with_path,
    tree_leaves,
    tree_map,
    tree_structure,
    tree_unflatten,
)
from zero_chex.dataclasses import MappableDataclassMixin
from zero_chex.devices import _check_sharding
from zero_chex.trees import (
    _float32_ulp_diff,
    _leaf_close,
    _leaf_close_ulp,
    _leaf_equal,
)
from zero_chex.types import DeviceProtocol, LeafValue, PmapSharding, ZeroArray


class _EmptyDevicesHolder:
    """Helper class implementing DevicesMethodProtocol with an empty devices() tuple."""

    def devices(self) -> tuple[DeviceProtocol, ...]:
        """Return empty devices tuple."""
        return ()


def test_tree_util_functions() -> None:
    """Test tree_flatten, tree_unflatten, tree_map, tree_all, and tree_structure."""
    assert format_tree_path(()) == "root"
    assert format_tree_path(("a", 0)) == "a/0"

    tree = {"a": [1, 2], "b": (3, 4)}
    leaves_with_path, treedef = tree_flatten_with_path(tree)
    assert leaves_with_path == [
        (("a", 0), 1),
        (("a", 1), 2),
        (("b", 0), 3),
        (("b", 1), 4),
    ]
    assert treedef.num_leaves == 4
    assert tree_leaves(tree) == [1, 2, 3, 4]
    assert tree_structure(tree) == treedef

    reconstructed = tree_unflatten(treedef, [10, 20, 30, 40])
    assert reconstructed == {"a": [10, 20], "b": (30, 40)}

    with pytest.raises(ValueError, match="Too few leaves"):
        tree_unflatten(treedef, [10, 20])
    with pytest.raises(ValueError, match="Too many leaves"):
        tree_unflatten(treedef, [10, 20, 30, 40, 50])

    # Non-string dictionary keys (int and tuple) must be preserved
    int_key_tree: dict[int | tuple[int, str], int] = {1: 10, (2, "k"): 20}
    ik_leaves, ik_def = tree_flatten(int_key_tree)
    assert tree_unflatten(ik_def, ik_leaves) == int_key_tree

    def _double_leaves(*leaves: LeafValue) -> LeafValue:
        """Double the first integer leaf.

        Args:
            *leaves: Input leaf values across mapped trees.

        Returns:
            Doubled integer leaf or original leaf value.
        """
        first = leaves[0]
        return first * 2 if isinstance(first, int) else first

    def _sum_leaves(*leaves: LeafValue) -> LeafValue:
        """Sum two integer leaves.

        Args:
            *leaves: Input leaf values across mapped trees.

        Returns:
            Sum of the first two integer leaves or the first leaf.
        """
        first, second = leaves[0], leaves[1]
        if isinstance(first, int) and isinstance(second, int):
            return first + second
        return first

    doubled = tree_map(_double_leaves, tree)
    assert doubled == {"a": [2, 4], "b": (6, 8)}

    added = tree_map(_sum_leaves, tree, doubled)
    assert added == {"a": [3, 6], "b": (9, 12)}

    with pytest.raises(ValueError, match="PyTree structure mismatch"):
        tree_map(_sum_leaves, tree, {"a": [1, 2]})

    assert tree_all({"a": True, "b": [1, True], "c": ZeroArray([1, 1], shape=(2,))})
    assert not tree_all({"a": True, "b": [0, True]})
    assert not tree_all({"a": ZeroArray([1, 0], shape=(2,))})

    leaves_flat, def_flat = tree_flatten(5)
    assert leaves_flat == [5]
    assert tree_unflatten(def_flat, [9]) == 9

    @dataclass
    class CustomNode(MappableDataclassMixin):
        """Dataclass testing _is_leaf_value and custom PyTree traversal."""

        val: int = 1

    node_inst = CustomNode(7)
    assert not _is_leaf_value(node_inst)
    nl_leaves, nl_def = tree_flatten(node_inst)
    assert nl_leaves == [7]
    assert tree_unflatten(nl_def, [11]) == CustomNode(11)


def test_tree_device_host_sharding_assertions() -> None:
    """Test assert_tree_is_on_device, assert_tree_is_on_host, and assert_tree_is_sharded."""
    cpu_dev = Device("cpu", 0)
    gpu_dev = Device("gpu", 0)
    sharding = PmapSharding([cpu_dev])

    cpu_arr = ZeroArray.zeros((2,), device=cpu_dev)
    gpu_arr = ZeroArray.zeros((2,), device=gpu_dev)
    mixed_arr = ZeroArray.zeros((2,), device=[gpu_dev, cpu_dev])
    sharded_arr = ZeroArray.zeros((2,), device=cpu_dev, sharding=sharding)

    assert not _check_sharding("plain_string")
    assert not _check_sharding(cpu_arr)
    assert _check_sharding(sharded_arr)

    assert_tree_is_on_device({"a": gpu_arr}, platform="gpu")
    assert_tree_is_on_device({"a": gpu_arr}, platform=("gpu", "tpu"), device=gpu_dev)
    with pytest.raises(AssertionError, match="not placed on any device"):
        assert_tree_is_on_device({"a": 42}, platform="gpu")
    with pytest.raises(AssertionError, match="empty devices"):
        assert_tree_is_on_device({"a": _EmptyDevicesHolder()}, platform="gpu")
    with pytest.raises(AssertionError, match="expected all in"):
        assert_tree_is_on_device({"a": cpu_arr}, platform="gpu")
    with pytest.raises(AssertionError, match="expected all in"):
        assert_tree_is_on_device({"a": mixed_arr}, platform="gpu")
    with pytest.raises(AssertionError, match="device mismatch"):
        assert_tree_is_on_device({"a": gpu_arr}, platform="gpu", device=Device("gpu", 1))

    assert_tree_is_on_host({"a": cpu_arr, "b": 42})
    with pytest.raises(AssertionError, match="Sharded array"):
        assert_tree_is_on_host({"a": sharded_arr})
    assert_tree_is_on_host({"a": sharded_arr}, allow_sharded_arrays=True)
    with pytest.raises(AssertionError, match="allow_cpu_device=False"):
        assert_tree_is_on_host({"a": cpu_arr}, allow_cpu_device=False)
    with pytest.raises(AssertionError, match="non-CPU device"):
        assert_tree_is_on_host({"a": gpu_arr})

    assert_tree_is_sharded({"a": sharded_arr})
    assert_tree_is_sharded({"a": sharded_arr}, devices=[cpu_dev])
    with pytest.raises(AssertionError, match="not sharded"):
        assert_tree_is_sharded({"a": cpu_arr})
    with pytest.raises(AssertionError, match="Leaf sharded across"):
        assert_tree_is_sharded({"a": sharded_arr}, devices=[gpu_dev])


def test_single_tree_assertions() -> None:
    """Test finite, ndarray, no_nones, shape_prefix, and shape_suffix tree assertions."""
    arr = ZeroArray.zeros((2, 3, 4))
    assert_tree_all_finite({"a": arr, "b": 1.0, "c": 1 + 2j})
    with pytest.raises(AssertionError, match="non-finite"):
        assert_tree_all_finite({"a": float("nan")})
    with pytest.raises(AssertionError, match="non-finite"):
        assert_tree_all_finite({"a": complex(1.0, float("nan"))})
    with pytest.raises(AssertionError, match="non-finite"):
        assert_tree_all_finite({"a": ZeroArray([float("inf")])})

    assert_tree_has_only_ndarrays({"a": arr})
    with pytest.raises(AssertionError, match="not an ndarray"):
        assert_tree_has_only_ndarrays({"a": 1})

    assert_tree_no_nans({"a": arr, "b": float("inf"), "c": 1 + 2j})
    with pytest.raises(AssertionError, match="contains NaN value"):
        assert_tree_no_nans({"a": float("nan")})
    with pytest.raises(AssertionError, match="contains NaN value"):
        assert_tree_no_nans({"a": complex(1.0, float("nan"))})

    assert_tree_no_nones({"a": arr, "b": 1})
    with pytest.raises(AssertionError, match="Tree is None"):
        assert_tree_no_nones(None)
    with pytest.raises(AssertionError, match="None detected"):
        assert_tree_no_nones({"a": None})

    assert_tree_shape({"a": arr, "b": ZeroArray.ones((2, 3, 4))}, ("B", 3, ...))
    with pytest.raises(AssertionError, match="does not match expected pattern"):
        assert_tree_shape({"a": arr, "b": ZeroArray.ones((5, 3, 4))}, ("B", 3, 4))

    assert_tree_shape_prefix({"a": arr}, (2, 3))
    with pytest.raises(AssertionError, match="expected prefix"):
        assert_tree_shape_prefix({"a": arr}, (2, 9))

    assert_tree_shape_suffix({"a": arr}, ())
    assert_tree_shape_suffix({"a": arr}, (3, 4))
    with pytest.raises(AssertionError, match="expected suffix"):
        assert_tree_shape_suffix({"a": arr}, (9, 4))


def _next_float32(val: float, steps: int = 1) -> float:
    """Step a Python float by `steps` IEEE-754 float32 ULPs.

    Args:
        val: Starting float value.
        steps: Signed number of float32 ULPs to advance.

    Returns:
        Float value shifted by `steps` float32 ULPs.
    """
    bits = struct.unpack("!i", struct.pack("!f", val))[0]
    return float(struct.unpack("!f", struct.pack("!i", bits + steps))[0])


def test_multi_tree_assertions() -> None:
    """Test pairwise and multi-tree assertions across structures, values, dtypes, shapes, and sizes."""
    v2_1ulp = _next_float32(2.0, 1)
    t1 = {"a": ZeroArray([1.0, 2.0], shape=(2,), dtype=DType.float32)}
    t2 = {"a": ZeroArray([1.0, v2_1ulp], shape=(2,), dtype=DType.float32)}
    t3 = {"a": ZeroArray([1.0, 5.0], shape=(2,), dtype=DType.float32)}
    t_int = {"a": ZeroArray([1, 2], shape=(2,), dtype=DType.int32)}
    t_diff_shape = {"a": ZeroArray([1.0, 2.0, 3.0], shape=(3,), dtype=DType.float32)}

    assert_trees_all_equal_structs(t1)
    assert_trees_all_equal_structs(t1, t2)
    with pytest.raises(AssertionError, match="different structures"):
        assert_trees_all_equal_structs(t1, [ZeroArray([1.0, 2.0], shape=(2,))])
    with pytest.raises(AssertionError, match="different structures"):
        assert_trees_all_equal_structs(t1, {"b": ZeroArray([1.0, 2.0], shape=(2,))})

    assert_trees_all_equal_comparator(lambda a, b: bool(a == b), lambda a, b: "err", t1)
    assert_trees_all_equal_comparator(lambda a, b: bool(a == b), lambda a, b: "err", t1, t1)

    assert_trees_all_close(t1, t2, rtol=1e-5, atol=1e-5)
    with pytest.raises(AssertionError, match="Leaves not close"):
        assert_trees_all_close(t1, t3)
    with pytest.raises(AssertionError, match="Leaves not close"):
        assert_trees_all_close({"a": 1 + 2j}, {"a": 1 + 99j})

    assert _leaf_close("abc", "abc")
    assert not _leaf_close("abc", "def")
    assert not _leaf_close(t1["a"], t_diff_shape["a"])
    assert _leaf_close(float("nan"), float("nan"), equal_nan=True)
    assert not _leaf_close(float("nan"), float("nan"), equal_nan=False)
    assert _leaf_close(complex(1.0, float("nan")), complex(1.0, float("nan")), equal_nan=True)
    assert _leaf_close(float("inf"), float("inf"))
    assert _leaf_close(complex(1.0, float("inf")), complex(1.0, float("inf")))
    assert not _leaf_close(float("inf"), float("-inf"))
    assert _leaf_close(1 + 2j, 1 + 2j)
    assert not _leaf_close(1 + 2j, 1 + 3j)

    # Test ignore_nans across tree assertions
    nan_tree_1 = {"a": ZeroArray([1.0, float("nan")], shape=(2,)), "b": float("nan")}
    nan_tree_2 = {"a": ZeroArray([1.0, float("nan")], shape=(2,)), "b": float("nan")}
    assert_trees_all_close(nan_tree_1, nan_tree_2, ignore_nans=True)
    assert_trees_all_close_ulp(nan_tree_1, nan_tree_2, maxulp=1, ignore_nans=True)
    assert_trees_all_equal(nan_tree_1, nan_tree_2, ignore_nans=True)
    assert_trees_all_equal_comparator(
        lambda x, y: bool(x == y),
        lambda x, y: "mismatch",
        {"a": float("nan"), "b": 2.0},
        {"a": float("nan"), "b": 2.0},
        ignore_nans=True,
    )
    assert_trees_all_equal_comparator(
        lambda x, y: True,
        lambda x, y: "mismatch",
        {"a": "text"},
        {"a": "text"},
        ignore_nans=True,
    )
    with pytest.raises(AssertionError, match="Leaves are not equal"):
        assert_trees_all_equal(
            {"a": ZeroArray([1.0, float("nan")], shape=(2,))},
            {"a": ZeroArray([2.0, float("nan")], shape=(2,))},
            ignore_nans=True,
        )
    with pytest.raises(AssertionError, match="ULPs"):
        assert_trees_all_close_ulp(
            {"a": ZeroArray([1.0, float("nan")], shape=(2,))},
            {"a": ZeroArray([5.0, float("nan")], shape=(2,))},
            maxulp=1,
            ignore_nans=True,
        )

    # ULP tests across magnitudes (1e-20, 1.0, 1e10, negative, sign boundary across 0, float64 overflow, complex)
    assert_trees_all_close_ulp(t1, t2, maxulp=1)
    assert_trees_all_close_ulp({"a": 1e10}, {"a": _next_float32(1e10, 1)}, maxulp=1)
    assert_trees_all_close_ulp({"a": 1e-20}, {"a": _next_float32(1e-20, 1)}, maxulp=1)
    assert_trees_all_close_ulp({"a": -2.0}, {"a": _next_float32(-2.0, 1)}, maxulp=1)
    assert _float32_ulp_diff(-0.0, 0.0) == 0
    pos_min = _next_float32(0.0, 1)
    neg_min = -pos_min
    assert _float32_ulp_diff(neg_min, pos_min) == 2
    assert _float32_ulp_diff(1e100, 1e100) == 0
    assert _float32_ulp_diff(1e100, 1e100 * (1.0 + 1e-15)) > 0
    assert _float32_ulp_diff(-1e100, -1e100 * (1.0 + 1e-15)) > 0
    assert_trees_all_close_ulp(
        ZeroArray([1.0, 2.0], shape=(2,), dtype="float64"),
        ZeroArray([1.0, 2.0], shape=(2,), dtype="float64"),
        maxulp=1,
    )
    assert _leaf_close_ulp("abc", "abc")
    assert not _leaf_close_ulp(t1["a"], t_diff_shape["a"])
    assert not _leaf_close_ulp(float("nan"), 1.0)
    assert _leaf_close_ulp(float("inf"), float("inf"))
    assert not _leaf_close_ulp(float("inf"), 1.0)
    assert _leaf_close_ulp(1 + 2j, complex(1.0, _next_float32(2.0, 1)), maxulp=1)
    assert not _leaf_close_ulp(1 + 2j, 1 + 5j, maxulp=1)
    with pytest.raises(AssertionError, match="ULPs"):
        assert_trees_all_close_ulp(t1, t3, maxulp=1)

    assert_trees_all_equal(t1, t1)
    assert_trees_all_equal(t1, t_int, strict=False)
    with pytest.raises(AssertionError, match="Leaves are not equal"):
        assert_trees_all_equal({"a": True}, {"a": 1}, strict=False)
    with pytest.raises(AssertionError, match="Leaves are not equal"):
        assert_trees_all_equal(t1, t_int, strict=True)
    with pytest.raises(AssertionError, match="Leaves are not equal"):
        assert_trees_all_equal(t1, t3)
    assert not _leaf_equal(t1["a"], t_diff_shape["a"])
    assert _leaf_equal("same", "same")
    assert _leaf_equal("same", "same", strict=True)

    assert_trees_all_equal_dtypes(t1)
    assert_trees_all_equal_dtypes(t1, t2)
    with pytest.raises(AssertionError, match=r"not a \(j-\)np array"):
        assert_trees_all_equal_dtypes({"a": 1}, {"a": 2})
    with pytest.raises(AssertionError, match="dtypes do not match"):
        assert_trees_all_equal_dtypes(t1, t_int)

    assert_trees_all_equal_shapes(t1, t2)
    with pytest.raises(AssertionError, match="shapes do not match"):
        assert_trees_all_equal_shapes(t1, t_diff_shape)

    assert_trees_all_equal_sizes(t1, t2)
    with pytest.raises(AssertionError, match="sizes do not match"):
        assert_trees_all_equal_sizes(t1, t_diff_shape)

    assert_trees_all_equal_shapes_and_dtypes(t1, t2)
    with pytest.raises(AssertionError, match="dtypes do not match"):
        assert_trees_all_equal_shapes_and_dtypes(t1, t_int)


def test_cross_ecosystem_pytree_integration(tmp_path: pathlib.Path) -> None:
    """Test zero-chex PyTree assertions and traversal across structural protocols and zero_jax registries.

    Args:
        tmp_path: Pytest temporary directory path.
    """
    from zero_chex.types import (
        DictKey,
        NestedScalarSequence,
        PyTree,
        Scalar,
        VariableLeafProtocol,
        ZeroArray,
    )

    _ = tmp_path

    class _PlainVariableStub:
        """Structural stub implementing VariableLeafProtocol without metadata."""

        def __init__(self, value: PyTree) -> None:
            """Initialize variable stub with inner value.

            Args:
                value: Inner PyTree value.
            """
            self._value = value

        @property
        def value(self) -> PyTree:
            """Return inner value."""
            return self._value

        def copy(self) -> VariableLeafProtocol:
            """Return shallow copy."""
            return _PlainVariableStub(self._value)

        def replace(self, value: PyTree | None = None) -> VariableLeafProtocol:
            """Return updated variable stub.

            Args:
                value: Optional replacement value.

            Returns:
                New _PlainVariableStub instance.
            """
            return _PlainVariableStub(self._value if value is None else value)

    class _MetadataVariableStub:
        """Structural stub implementing MetadataVariableLeafProtocol."""

        def __init__(self, value: PyTree, sharding: Sequence[str] | None = None) -> None:
            """Initialize metadata-bearing variable stub.

            Args:
                value: Inner PyTree value.
                sharding: Optional sharding axis sequence stored in metadata.
            """
            self._value = value
            self._meta: dict[str, PyTree] = {"sharding": tuple(sharding)} if sharding is not None else {}

        @property
        def value(self) -> PyTree:
            """Return inner value."""
            return self._value

        @property
        def metadata(self) -> Mapping[str, PyTree]:
            """Return metadata dictionary."""
            return self._meta

        def copy(self) -> VariableLeafProtocol:
            """Return shallow copy."""
            raw_s = self._meta.get("sharding")
            sharding_seq = tuple(str(x) for x in raw_s) if isinstance(raw_s, tuple) else None
            return _MetadataVariableStub(self._value, sharding=sharding_seq)

        def replace(self, value: PyTree | None = None) -> VariableLeafProtocol:
            """Return updated metadata variable stub.

            Args:
                value: Optional replacement value.

            Returns:
                New _MetadataVariableStub instance.
            """
            raw_s = self._meta.get("sharding")
            sharding_seq = tuple(str(x) for x in raw_s) if isinstance(raw_s, tuple) else None
            return _MetadataVariableStub(self._value if value is None else value, sharding=sharding_seq)

    class _StateMapStub:
        """Structural stub implementing StateMappingProtocol."""

        def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
            """Initialize state mapping stub.

            Args:
                mapping: Optional key-to-PyTree mapping.
            """
            self._data: dict[str, PyTree] = dict(mapping) if mapping is not None else {}

        def keys(self) -> Iterable[DictKey]:
            """Return mapping keys."""
            return tuple(self._data.keys())

        def __getitem__(self, key: DictKey) -> PyTree:
            """Retrieve child PyTree by key.

            Args:
                key: String key.

            Returns:
                Child PyTree value.
            """
            return self._data[str(key)]

        def __len__(self) -> int:
            """Return entry count."""
            return len(self._data)

        def __iter__(self) -> Iterator[DictKey]:
            """Iterate over mapping keys."""
            return iter(tuple(self._data.keys()))

    class _FrozenMapStub(_StateMapStub):
        """Distinct StateMappingProtocol subclass mimicking FrozenDict."""

    class _AdamStateTuple(NamedTuple):
        """NamedTuplePyTreeProtocol container mimicking optimizer state tuples."""

        step: PyTree
        mu: PyTree
        nu: PyTree

    class _ArrayMetaStub:
        """Structural stub implementing ArrayMetadataDescriptorProtocol."""

        def __init__(self, shape: tuple[int, ...], dtype: str) -> None:
            """Initialize metadata descriptor.

            Args:
                shape: Shape tuple.
                dtype: Canonical dtype string.
            """
            self._shape = shape
            self._dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            """Return shape tuple."""
            return self._shape

        @property
        def dtype(self) -> str:
            """Return dtype string."""
            return self._dtype

    class _MetadataArrayStub:
        """Structural stub implementing MetadataArrayProtocol."""

        def __init__(self, shape: tuple[int, ...], dtype: str) -> None:
            """Initialize metadata-backed array stub.

            Args:
                shape: Shape tuple.
                dtype: Canonical dtype string.
            """
            self._meta = _ArrayMetaStub(shape, dtype)

        @property
        def metadata(self) -> _ArrayMetaStub:
            """Return metadata descriptor."""
            return self._meta

    class _SerializedBufferStub:
        """Structural stub implementing NestedToListArrayProtocol."""

        def __init__(self, data: NestedScalarSequence | Scalar, shape: tuple[int, ...], dtype: str) -> None:
            """Initialize host-serialized array buffer stub.

            Args:
                data: Nested scalar list or 0-D scalar.
                shape: Static shape tuple.
                dtype: Canonical dtype string.
            """
            self._data = data
            self._shape = shape
            self._dtype = dtype

        @property
        def shape(self) -> tuple[int, ...]:
            """Return static shape tuple."""
            return self._shape

        @property
        def dtype(self) -> str:
            """Return canonical dtype string."""
            return self._dtype

        def tolist(self) -> NestedScalarSequence | Scalar:
            """Return nested list or scalar payload."""
            return self._data

    class _CustomShardingStub:
        """Structural stub implementing ShardingProtocol."""

        def __init__(self, devs: Sequence[DeviceProtocol]) -> None:
            """Initialize custom sharding stub.

            Args:
                devs: Participating devices.
            """
            self._devs: frozenset[DeviceProtocol] = frozenset(devs)

        @property
        def device_set(self) -> frozenset[DeviceProtocol]:
            """Return participating device frozenset."""
            return self._devs

        @property
        def is_fully_replicated(self) -> bool:
            """Return False to indicate active partitioning."""
            return False

    @std_dc.dataclass(frozen=True)
    class _SentinelLeaf:
        """Zero-field unregistered dataclass sentinel leaf."""

    # 1. StateMappingProtocol & MetadataVariableLeafProtocol / VariableLeafProtocol
    w1 = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    b1 = jnp.array([0.5, -0.5])
    mean1 = jnp.array([0.0, 0.0])
    state_1 = _StateMapStub(
        {
            "linear": _StateMapStub({"kernel": _MetadataVariableStub(w1), "bias": _MetadataVariableStub(b1)}),
            "bn": _StateMapStub({"mean": _PlainVariableStub(mean1)}),
        }
    )
    state_2 = _StateMapStub(
        {
            "linear": _StateMapStub(
                {
                    "kernel": _MetadataVariableStub(jnp.array([[1.0, 2.0], [3.0, 4.0]])),
                    "bias": _MetadataVariableStub(jnp.array([0.5, -0.5])),
                }
            ),
            "bn": _StateMapStub({"mean": _PlainVariableStub(jnp.array([0.0, 0.0]))}),
        }
    )

    assert_trees_all_equal_structs(state_1, state_2)
    assert_trees_all_equal_shapes(state_1, state_2)
    assert_trees_all_equal_dtypes(state_1, state_2)
    assert_trees_all_close(state_1, state_2)
    assert_tree_has_only_ndarrays(state_1)

    def _identity_leaf(*leaves: LeafValue) -> LeafValue:
        """Return first leaf unchanged.

        Args:
            *leaves: Input leaf values.

        Returns:
            First leaf value.
        """
        return leaves[0]

    mapped_state = tree_map(_identity_leaf, state_1)
    assert isinstance(mapped_state, _StateMapStub)
    assert_trees_all_equal_structs(state_1, mapped_state)

    fdict_1 = _FrozenMapStub({"w": w1, "b": b1})
    fdict_2 = _FrozenMapStub({"w": jnp.array([[1.0, 2.0], [3.0, 4.0]]), "b": jnp.array([0.5, -0.5])})
    assert_trees_all_equal_structs(fdict_1, fdict_2)
    assert_trees_all_close(fdict_1, fdict_2)
    mapped_fdict = tree_map(_identity_leaf, fdict_1)
    assert isinstance(mapped_fdict, _FrozenMapStub)

    assert tree_all(_StateMapStub({"p": _MetadataVariableStub(jnp.array([1.0, 2.0]))}))
    assert not tree_all(_StateMapStub({"p": _MetadataVariableStub(jnp.array([1.0, 0.0]))}))

    # 2. NamedTuplePyTreeProtocol & CompilerTensor (0-D and 2-D)
    ct1 = CompilerTensor([[1.0, 2.0]], TensorConfig(shape=(1, 2), dtype="float32"))
    ct2 = CompilerTensor([[1.0, 2.0]], TensorConfig(shape=(1, 2), dtype="float32"))
    ct0 = ensure_tensor(0)
    assert_trees_all_close({"t": ct1, "s": ct0}, {"t": ct2, "s": ensure_tensor(0)})

    adam_s1 = _AdamStateTuple(
        step=jnp.array(1),
        mu={"w": jnp.array([1.0, 2.0])},
        nu={"w": jnp.array([0.1, 0.2])},
    )
    adam_s2 = _AdamStateTuple(
        step=jnp.array(1),
        mu={"w": jnp.array([1.0, 2.0])},
        nu={"w": jnp.array([0.1, 0.2])},
    )
    assert_trees_all_equal_structs(adam_s1, adam_s2)
    assert_trees_all_close(adam_s1, adam_s2)
    assert_trees_all_equal_shapes_and_dtypes(adam_s1, adam_s2)
    mapped_opt_state = tree_map(_identity_leaf, adam_s1)
    assert_trees_all_equal_structs(adam_s1, mapped_opt_state)

    # 3. MetadataArrayProtocol & ArrayMetadataDescriptorProtocol
    shm_arr = _MetadataArrayStub((3,), "float32")
    shm_meta = shm_arr.metadata
    assert_tree_has_only_ndarrays({"arr": shm_arr, "meta": shm_meta})
    assert_trees_all_equal_shapes({"arr": shm_arr}, {"arr": ZeroArray([1.0, 2.0, 3.0], shape=(3,))})
    assert_trees_all_equal_dtypes({"arr": shm_arr}, {"arr": ZeroArray([1.0, 2.0, 3.0], shape=(3,))})
    assert_trees_all_equal_dtypes({"arr": shm_meta}, {"arr": ZeroArray([1.0, 2.0, 3.0], shape=(3,))})

    # 4. Zero-field sentinel leaf comparisons
    assert _leaf_close(_SentinelLeaf(), _SentinelLeaf())
    assert _leaf_equal(_SentinelLeaf(), _SentinelLeaf())
    assert not _leaf_close(_SentinelLeaf(), 1.0)
    assert not _leaf_equal(_SentinelLeaf(), 1.0)
    assert_trees_all_close({"m": _SentinelLeaf(), "w": jnp.array([1.0])}, {"m": _SentinelLeaf(), "w": jnp.array([1.0])})
    assert_trees_all_equal({"m": _SentinelLeaf(), "w": jnp.array([1.0])}, {"m": _SentinelLeaf(), "w": jnp.array([1.0])})

    # 5. NestedToListArrayProtocol host-serialized buffers
    sa_1 = _SerializedBufferStub([[1.0, 2.0], [3.0, 4.0]], shape=(2, 2), dtype="float32")
    sa_2 = _SerializedBufferStub([[1.0, 2.0], [3.0, 4.0]], shape=(2, 2), dtype="float32")
    sa_0d = _SerializedBufferStub(5.0, shape=(), dtype="float32")
    assert_tree_has_only_ndarrays({"sa": sa_1})
    assert_trees_all_close({"sa": sa_1, "s0": sa_0d}, {"sa": sa_2, "s0": sa_0d})
    assert_trees_all_equal_shapes_and_dtypes({"sa": sa_1}, {"sa": sa_2})
    assert_trees_all_finite({"sa": sa_1})
    assert tree_all({"sa": sa_1})
    assert not tree_all({"sa": _SerializedBufferStub([1.0, 0.0], shape=(2,), dtype="float32")})
    assert_tree_is_on_host({"sa": sa_1}, allow_cpu_device=False)
    assert_tree_is_on_device({"sa": sa_1}, platform="cpu")

    # 6. Sharding and device assertions across NamedSharding, PartitionSpec, ShardingProtocol, and Variable protocols
    mesh = Mesh(devices=["cpu:0", "cpu:1"], axis_names=("x",))
    named_sharding = NamedSharding(mesh, PartitionSpec(("x",)))
    base_12 = jnp.array([1.0, 2.0])
    assert isinstance(base_12, jnp.ndarray)
    sharded_jax = jnp.ndarray(base_12._tensor, sharding=named_sharding)
    pspec_jax = jnp.ndarray(base_12._tensor, sharding=PartitionSpec(("x",)))
    log_mesh = LogicalMesh({"x": 2})
    _ = log_mesh
    custom_sharding = _CustomShardingStub([Device("cpu", 0), Device("cpu", 1)])
    custom_sharded_jax = jnp.ndarray(base_12._tensor, sharding=custom_sharding)
    sharded_state = _StateMapStub(
        {
            "named": _MetadataVariableStub(sharded_jax),
            "pspec": _MetadataVariableStub(jnp.array([1.0, 2.0]), sharding=("x",)),
            "custom": _PlainVariableStub(custom_sharded_jax),
        }
    )
    sharded_fdict = _FrozenMapStub({"a": sharded_jax, "b": pspec_jax, "c": custom_sharded_jax})

    assert_tree_is_sharded(sharded_state)
    assert_tree_is_sharded(sharded_fdict)
    assert_tree_is_sharded({"o": custom_sharded_jax}, devices=[Device("cpu", 0), Device("cpu", 1)])
    assert_tree_is_sharded({"p": pspec_jax}, devices=[Device("cpu", 0), Device("cpu", 1)])
    assert not _check_sharding(_PlainVariableStub(1.0))
    with pytest.raises(AssertionError, match="sharded across"):
        assert_tree_is_sharded({"a": sharded_jax}, devices=[Device("cpu", 0)])

    assert_tree_is_on_device(
        {"a": sharded_jax, "b": custom_sharded_jax, "p": pspec_jax, "c": ct1, "v": _MetadataVariableStub(ct1)},
        platform="cpu",
    )
    assert_tree_is_on_host({"a": jnp.array([1.0, 2.0]), "c": ct1, "p_scalar": _PlainVariableStub(1.0)})
    plain_mesh = Mesh(devices=["cpu"], axis_names=("x",))
    base_1 = jnp.array([1.0])
    assert isinstance(base_1, jnp.ndarray)
    plain_sharded = jnp.ndarray(base_1._tensor, sharding=NamedSharding(plain_mesh, PartitionSpec(("x",))))
    assert_tree_is_sharded({"p": plain_sharded}, devices=[Device("cpu", 0)])
    from ml_switcheroo_compiler.core.device import Device as CompilerDevice

    from zero_chex.devices import _coerce_device_item

    assert _coerce_device_item(CompilerDevice("cpu", 0)) == Device("cpu", 0)

    def _expect_jax_ndarray_child(child: JaxPyTree) -> jnp.ndarray:
        """Narrow a zero_jax PyTree child leaf to ``jnp.ndarray``.

        Args:
            child: Candidate PyTree child leaf.

        Returns:
            Verified ``jnp.ndarray`` leaf.
        """
        assert isinstance(child, jnp.ndarray)
        return child

    # 7. External zero_jax.tree_util registration delegation with pure per-node PyTreeDef.aux_data
    @std_dc.dataclass
    class _JaxKeyedBox:
        """Custom container registered via zero_jax.tree_util.register_pytree_with_keys."""

        x: jnp.ndarray

    jax_tree_util.register_pytree_with_keys(
        _JaxKeyedBox,
        lambda b: ([(jax_tree_util.GetAttrKey("x"), b.x)], ("keyed_aux",)),
        lambda _aux, children: _JaxKeyedBox(_expect_jax_ndarray_child(children[0])),
    )
    box1 = _JaxKeyedBox(base_12)
    _, box_def = tree_flatten(box1)
    assert box_def.aux_data == ("keyed_aux",)
    box2 = tree_map(_identity_leaf, box1)
    assert isinstance(box2, _JaxKeyedBox)
    assert_trees_all_close(box1, box2)

    @std_dc.dataclass
    class _JaxRecordBox:
        """Custom container registered via zero_jax.tree_util.register_pytree_node with per-instance aux_data."""

        record_id: int
        x: jnp.ndarray

    jax_tree_util.register_pytree_node(
        _JaxRecordBox,
        lambda b: ([b.x], b.record_id),
        lambda aux_id, children: _JaxRecordBox(int(aux_id), _expect_jax_ndarray_child(children[0])),
    )
    base_34 = jnp.array([3.0, 4.0])
    assert isinstance(base_34, jnp.ndarray)
    rbox1 = _JaxRecordBox(101, base_34)
    rbox2 = _JaxRecordBox(202, base_34)
    rleaves1, rdef1 = tree_flatten(rbox1)
    rleaves2, rdef2 = tree_flatten(rbox2)
    assert rdef1.aux_data == 101 and rdef2.aux_data == 202
    rebuilt1 = tree_unflatten(rdef1, rleaves1)
    rebuilt2 = tree_unflatten(rdef2, rleaves2)
    assert isinstance(rebuilt1, _JaxRecordBox) and rebuilt1.record_id == 101
    assert isinstance(rebuilt2, _JaxRecordBox) and rebuilt2.record_id == 202
    assert_trees_all_close(rbox1, rebuilt1)
    mapped_rbox = tree_map(_identity_leaf, rbox1)
    assert isinstance(mapped_rbox, _JaxRecordBox) and mapped_rbox.record_id == 101


def test_eager_ir_and_aot_proxy_tensor_tree_assertions() -> None:
    """Verify eager compiler-op IR routing and AoT ProxyTensor chex::AssertAllFinite / AssertShape emission."""
    from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
    from ml_switcheroo_compiler.core.errors import CompilerError
    from ml_switcheroo_compiler.interpreter.eager_ir import (
        eager_ir_audit_scope,
        get_eager_ir_proven_graphs,
        get_eager_ir_step_count,
    )
    from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
    from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession
    from ml_switcheroo_ir import (
        Invalid,
        LogicalNode,
        Ok,
        ProvenGraph,
        SymInt,
        Valid,
        eliminate_dead_nodes,
        prove_acyclic_sorted,
        upgrade_to_schema_valid,
    )

    from zero_chex import disable_asserts, enable_asserts
    from zero_chex._src.asserts_internal import extract_flat_scalars
    from zero_chex.trees import check_trees_all_finite_validation
    from zero_chex.types import PyTree, VariableLeafProtocol

    class _VarProxyStub:
        """Structural VariableLeafProtocol wrapper around an eager or traced tensor payload."""

        def __init__(self, payload: PyTree) -> None:
            """Initialize variable stub.

            Args:
                payload: Wrapped eager or traced tensor value.
            """
            self._payload = payload

        @property
        def value(self) -> PyTree:
            """Return wrapped tensor payload."""
            return self._payload

        def copy(self) -> VariableLeafProtocol:
            """Return shallow copy of variable stub."""
            return _VarProxyStub(self._payload)

        def replace(self, value: PyTree | None = None) -> VariableLeafProtocol:
            """Return variable stub with updated payload.

            Args:
                value: Optional replacement payload.

            Returns:
                Updated VariableLeafProtocol stub.
            """
            return _VarProxyStub(self._payload if value is None else value)

    class _HostSeqStub:
        """NestedToListArrayProtocol stub bypassing CompilerTensor lift to test fallback paths."""

        def __init__(self, payload: list[float], shape: tuple[int, ...]) -> None:
            """Initialize host sequence stub.

            Args:
                payload: Flat float sequence.
                shape: Static integer shape tuple.
            """
            self._payload = payload
            self._shape = shape

        @property
        def shape(self) -> tuple[int, ...]:
            """Return static shape tuple."""
            return self._shape

        @property
        def dtype(self) -> str:
            """Return canonical dtype name."""
            return "float32"

        def tolist(self) -> list[float]:
            """Return host float list."""
            return list(self._payload)

    # 1. Eager mode finiteness & closeness routed through ml_switcheroo_compiler.ops (get_eager_ir_step_count() > 0)
    z_fin = ZeroArray([1.0, -2.5], shape=(2,), dtype=DType.float32)
    ct_fin = CompilerTensor([3.0, 4.0], TensorConfig(shape=(2,), dtype=CompilerDType.float32))
    j_fin = jnp.array([5.0, 6.0], dtype="float32")
    with eager_ir_audit_scope():
        assert_tree_all_finite({"z": z_fin, "ct": ct_fin, "j": j_fin, "v": _VarProxyStub(ct_fin)})
        assert get_eager_ir_step_count() > 0
        assert len(get_eager_ir_proven_graphs()) > 0

    with eager_ir_audit_scope():
        val_ok = check_trees_all_finite_validation({"z": z_fin}, {"ct": ct_fin})
        assert isinstance(val_ok, Valid)
        assert get_eager_ir_step_count() > 0

    with eager_ir_audit_scope():
        val_bad = check_trees_all_finite_validation(
            {"z_inf": ZeroArray([1.0, float("inf")], shape=(2,), dtype=DType.float32)},
            {"opaque_nan": ZeroArray([float("nan")], shape=(1,), dtype="unknown_custom_dtype")},
        )
        assert isinstance(val_bad, Invalid)
        assert len(val_bad.errors) == 2
        assert get_eager_ir_step_count() > 0

    with pytest.raises(AssertionError, match="non-finite"):
        assert_trees_all_finite(
            {"a": z_fin},
            {"a": ZeroArray([1.0, float("nan")], shape=(2,), dtype=DType.float32)},
        )

    disable_asserts()
    try:
        assert_trees_all_finite({"a": ZeroArray([float("nan")], shape=(1,))})
    finally:
        enable_asserts()

    # Eager closeness across bool/uint promotion, infinities, NaNs (equal_nan=False vs True), and shape mismatches
    ct_bool_a = CompilerTensor([True, False], TensorConfig(shape=(2,), dtype=CompilerDType.bool))
    ct_bool_b = CompilerTensor([True, False], TensorConfig(shape=(2,), dtype=CompilerDType.bool))
    ct_u32_a = CompilerTensor([10, 20], TensorConfig(shape=(2,), dtype=CompilerDType.uint32))
    ct_u32_b = CompilerTensor([10, 20], TensorConfig(shape=(2,), dtype=CompilerDType.uint32))
    with eager_ir_audit_scope():
        assert_trees_all_close({"b": ct_bool_a, "u": ct_u32_a}, {"b": ct_bool_b, "u": ct_u32_b})
        assert get_eager_ir_step_count() > 0

    assert_trees_all_close(
        {"inf": ZeroArray([1.0, float("inf")], shape=(2,))},
        {"inf": ZeroArray([1.0, float("inf")], shape=(2,))},
    )
    with pytest.raises(AssertionError, match="Leaves not close"):
        assert_trees_all_close(
            {"inf": ZeroArray([float("inf")], shape=(1,))},
            {"inf": ZeroArray([float("-inf")], shape=(1,))},
        )
    with pytest.raises(AssertionError, match="Leaves not close"):
        assert_trees_all_close(
            {"inf": ZeroArray([1.0], shape=(1,))},
            {"inf": ZeroArray([float("inf")], shape=(1,))},
        )
    with pytest.raises(AssertionError, match="Leaves not close"):
        assert_trees_all_close(
            {"nan": ZeroArray([1.0, float("nan")], shape=(2,))},
            {"nan": ZeroArray([1.0, float("nan")], shape=(2,))},
            equal_nan=False,
        )
    with pytest.raises(AssertionError, match="Leaves not close"):
        assert_trees_all_close({"s": ct_fin}, {"s": CompilerTensor([3.0], TensorConfig(shape=(1,), dtype="float32"))})

    # Fallback _leaf_close shape mismatch when leaves are not CompilerTensor-liftable
    assert not _leaf_close(_HostSeqStub([1.0, 2.0], (2,)), _HostSeqStub([1.0, 2.0, 3.0], (3,)))

    # extract_flat_scalars on concrete CompilerTensor via assert_tree_no_nans
    assert_tree_no_nans({"ct": ct_fin})
    with pytest.raises(AssertionError, match="contains NaN"):
        assert_tree_no_nans({"ct": CompilerTensor([float("nan")], TensorConfig(shape=(1,), dtype="float32"))})

    # 2. AoT TracerSession: ProxyTensor leaves never call .to_backend_array() and emit chex::Assert*
    pre_session_proxy = ProxyTensor("x_var_pre", ("B", 4), dtype="custom_opaque_dtype")
    pre_session_f32 = ProxyTensor("x_pre_f32", ("B", 4), dtype="float32")
    assert extract_flat_scalars(pre_session_proxy) == []

    with TracerSession(name="ChexTreeAoT") as session:
        p_raw = ProxyTensor("x_raw", ("B", 4), dtype="float32")
        p_ct = CompilerTensor(
            ProxyTensor("x_ct", (SymInt("B"), 4), dtype="float32"),
            TensorConfig(shape=("B", 4), dtype=CompilerDType.float32),
        )
        p_jax = jnp.ndarray(
            CompilerTensor(
                ProxyTensor("x_jax", ("B", 4), dtype="float32"),
                TensorConfig(shape=("B", 4), dtype=CompilerDType.float32),
            )
        )
        p_var = _VarProxyStub(pre_session_proxy)

        # Confirm Wave-2 CompilerTensor(ProxyTensor).to_backend_array() forbids silent zero coercion
        with pytest.raises(CompilerError):
            p_ct.to_backend_array()

        # Pre-seed a node ID collision at index 1 (len(nodes) == 1) to verify deterministic collision avoidance
        session.graph.nodes["chex_assertallfinite_1"] = LogicalNode(
            id="chex_assertallfinite_1",
            op_type="Identity",
            inputs=["x_raw"],
            outputs=["chex_assertallfinite_1"],
            shape_metadata=("B", 4),
        )

        traced_tree: dict[str, PyTree] = {
            "raw": p_raw,
            "ct": p_ct,
            "jax": p_jax,
            "var": p_var,
            "pre_f32": pre_session_f32,
        }
        assert_tree_has_only_ndarrays(traced_tree)
        assert_tree_all_finite(traced_tree)
        assert_trees_all_finite(traced_tree)
        assert_tree_shape(traced_tree, ("B", 4))

        # Only declare x_raw as a graph output so all chex::Assert* outputs are unreferenced
        session.graph.outputs = ["x_raw"]

    # Verify chex::AssertAllFinite and chex::AssertShape survive eliminate_dead_nodes and upgrade to ProvenGraph
    cleaned_graph = eliminate_dead_nodes(session.graph)
    chex_finite_nodes = [
        n for n in cleaned_graph.nodes.values() if n.domain == "chex" and n.op_type == "AssertAllFinite"
    ]
    chex_shape_nodes = [n for n in cleaned_graph.nodes.values() if n.domain == "chex" and n.op_type == "AssertShape"]
    assert len(chex_finite_nodes) == 10
    assert len(chex_shape_nodes) == 5
    assert "x_var_pre" in cleaned_graph.inputs
    assert "x_pre_f32" in cleaned_graph.inputs
    assert cleaned_graph.input_specs["x_var_pre"].dtype == DType.float32
    assert cleaned_graph.input_specs["x_pre_f32"].dtype == DType.float32

    acyclic_res = prove_acyclic_sorted(cleaned_graph)
    assert isinstance(acyclic_res, Ok)
    schema_res = upgrade_to_schema_valid(acyclic_res.value)
    assert isinstance(schema_res, Valid)
    proven_aot = schema_res.value
    assert isinstance(proven_aot, ProvenGraph)

    # Execute the proven AoT graph via evaluate_graph on valid finite inputs vs NaN vs wrong-shape inputs
    valid_row = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]]
    valid_ct = CompilerTensor(valid_row, TensorConfig(shape=(3, 4), dtype=CompilerDType.float32))
    eval_out = evaluate_graph(
        proven_aot,
        {
            "x_raw": valid_ct,
            "x_ct": valid_ct,
            "x_jax": valid_ct,
            "x_var_pre": valid_ct,
            "x_pre_f32": valid_ct,
        },
    )
    assert "x_raw" in eval_out

    nan_ct = CompilerTensor(
        [[1.0, float("nan"), 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        TensorConfig(shape=(3, 4), dtype=CompilerDType.float32),
    )
    with pytest.raises(AssertionError, match="non-finite"):
        evaluate_graph(
            proven_aot,
            {
                "x_raw": valid_ct,
                "x_ct": nan_ct,
                "x_jax": valid_ct,
                "x_var_pre": valid_ct,
                "x_pre_f32": valid_ct,
            },
        )

    wrong_shape_ct = CompilerTensor([[1.0, 2.0], [3.0, 4.0]], TensorConfig(shape=(2, 2), dtype=CompilerDType.float32))
    with pytest.raises(AssertionError, match="does not match expected"):
        evaluate_graph(
            proven_aot,
            {
                "x_raw": wrong_shape_ct,
                "x_ct": valid_ct,
                "x_jax": valid_ct,
                "x_var_pre": valid_ct,
                "x_pre_f32": valid_ct,
            },
        )
