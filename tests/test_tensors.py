"""Tests for tensor shape, rank, axis dimension, size, and dtype assertions."""

from __future__ import annotations

import pytest
import zero_jax.numpy as jnp
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig, ensure_tensor
from ml_switcheroo_ir import DType, TensorShape, TensorSpec

from zero_chex import (
    assert_axis_dimension,
    assert_axis_dimension_comparator,
    assert_axis_dimension_gt,
    assert_axis_dimension_gteq,
    assert_axis_dimension_lt,
    assert_axis_dimension_lteq,
    assert_equal_rank,
    assert_equal_shape,
    assert_equal_shape_prefix,
    assert_equal_shape_suffix,
    assert_equal_size,
    assert_is_broadcastable,
    assert_rank,
    assert_shape,
    assert_size,
    assert_type,
)
from zero_chex._src.asserts_internal import (
    dtypes_match as _dtypes_match,
)
from zero_chex._src.asserts_internal import (
    get_leaf_shape as _get_shape,
)
from zero_chex._src.asserts_internal import (
    get_leaf_type as _get_type,
)
from zero_chex._src.asserts_internal import (
    normalize_dtype_str as _normalize_dtype,
)
from zero_chex.assertions import _dim_matches
from zero_chex.types import NestedScalarSequence, PyTree, Scalar, VariableLeafProtocol, ZeroArray


class _VariableLeafStub:
    """Structural stub implementing VariableLeafProtocol for tensor assertion tests."""

    def __init__(self, value: PyTree) -> None:
        """Initialize variable stub with inner value.

        Args:
            value: Wrapped tensor or scalar value.
        """
        self._value = value

    @property
    def value(self) -> PyTree:
        """Return wrapped tensor or scalar value."""
        return self._value

    def copy(self) -> VariableLeafProtocol:
        """Return shallow copy of variable stub."""
        return _VariableLeafStub(self._value)

    def replace(self, value: PyTree | None = None) -> VariableLeafProtocol:
        """Return variable stub with replaced value.

        Args:
            value: Optional replacement value.

        Returns:
            Updated VariableLeafProtocol stub.
        """
        return _VariableLeafStub(self._value if value is None else value)


class _ArrayMetaStub:
    """Structural stub implementing ArrayMetadataDescriptorProtocol."""

    def __init__(self, shape: tuple[int, ...], dtype: str) -> None:
        """Initialize metadata stub with shape and dtype.

        Args:
            shape: Array shape tuple.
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
            shape: Array shape tuple.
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
        """Initialize serialized buffer stub.

        Args:
            data: Nested list or 0-D scalar payload.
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


class _CustomDTypeName:
    """Helper class implementing DTypeLikeProtocol with a .name property."""

    def __init__(self, name: str) -> None:
        """Initialize with dtype name.

        Args:
            name: The dtype name string.
        """
        self._name = name

    @property
    def name(self) -> str:
        """Return the dtype name."""
        return self._name


class _CustomTensorShapeHolder:
    """Helper class exposing a TensorShape on .shape."""

    def __init__(self, dims: tuple[int, ...]) -> None:
        """Initialize with dims tuple.

        Args:
            dims: Dimension sizes.
        """
        self._shape = TensorShape(dims)

    @property
    def shape(self) -> TensorShape:
        """Return TensorShape."""
        return self._shape


class _CustomTupleShapeHolder:
    """Helper class exposing a plain tuple on .shape."""

    def __init__(self, dims: tuple[int, ...]) -> None:
        """Initialize with dims tuple.

        Args:
            dims: Dimension sizes.
        """
        self._shape = dims

    @property
    def shape(self) -> tuple[int, ...]:
        """Return shape tuple."""
        return self._shape


def test_internal_tensor_helpers() -> None:
    """Test _get_shape, _normalize_dtype, _get_type, and _dim_matches edge cases."""
    assert _get_shape([]) == (0,)
    assert _get_shape([[1, 2], [3, 4]]) == (2, 2)
    assert _get_shape(42) == ()
    assert _get_shape(TensorSpec(shape=(3, 4), dtype=DType.float32)) == (3, 4)
    assert _get_shape(_CustomTensorShapeHolder((5, 6))) == (5, 6)
    assert _get_shape(_CustomTupleShapeHolder((7, 8))) == (7, 8)
    with pytest.raises(AssertionError, match="Ragged sequence"):
        _get_shape([[1, 2], [3]])

    assert _normalize_dtype(DType.float32) == "float32"
    assert _normalize_dtype(_CustomDTypeName("Float64")) == "float64"
    assert _normalize_dtype(_CustomDTypeName("DType.bool_")) == "bool"
    with pytest.raises(ValueError, match="Unrecognized dtype name"):
        _normalize_dtype(_CustomDTypeName("not_a_real_dtype"))
    assert _normalize_dtype(bool) == "bool"
    assert _normalize_dtype(int) == "int"
    assert _normalize_dtype(float) == "float"
    assert _normalize_dtype(complex) == "complex"
    assert _normalize_dtype(str) == "str"
    assert _normalize_dtype("DType.int32") == "int32"
    assert _normalize_dtype("bool_") == "bool"

    assert _get_type("hello") == "str"
    assert _get_type(TensorSpec(shape=(2,), dtype=DType.int64)) == DType.int64
    assert _dtypes_match("float32", float)
    assert _dtypes_match(float, "float32")
    assert not _dtypes_match("int32", float)
    assert not _dtypes_match("float32", "float64")
    assert not _dim_matches(3, ...)
    assert _dim_matches(3, "B", None)


def test_assert_axis_dimensions() -> None:
    """Test all axis dimension assertions and comparator failure cases."""
    x = ZeroArray.zeros((2, 3, 4))
    assert_axis_dimension(x, 0, 2)
    assert_axis_dimension(x, 1, 3)
    assert_axis_dimension(x, -1, 4)

    with pytest.raises(AssertionError, match="out of bounds"):
        assert_axis_dimension(x, 3, 2)
    with pytest.raises(AssertionError, match="out of bounds"):
        assert_axis_dimension(x, -4, 2)
    with pytest.raises(AssertionError, match="equal to 5"):
        assert_axis_dimension(x, 0, 5)
    with pytest.raises(AssertionError, match="Expected tensor to have dimension on axis 0"):
        assert_axis_dimension_comparator(x, 0, lambda d: d == 99, error_string="")

    assert_axis_dimension_gt(x, 1, 2)
    with pytest.raises(AssertionError, match="greater than 3"):
        assert_axis_dimension_gt(x, 1, 3)

    assert_axis_dimension_gteq(x, 1, 3)
    assert_axis_dimension_gteq(x, 1, 2)
    with pytest.raises(AssertionError, match="greater than or equal to 4"):
        assert_axis_dimension_gteq(x, 1, 4)

    assert_axis_dimension_lt(x, 1, 4)
    with pytest.raises(AssertionError, match="less than 3"):
        assert_axis_dimension_lt(x, 1, 3)

    assert_axis_dimension_lteq(x, 1, 3)
    assert_axis_dimension_lteq(x, 1, 4)
    with pytest.raises(AssertionError, match="less than or equal to 2"):
        assert_axis_dimension_lteq(x, 1, 2)


def test_assert_equal_rank_shape_prefix_suffix_size() -> None:
    """Test multi-array equality assertions for rank, shape, prefix, suffix, and size."""
    x = ZeroArray.zeros((2, 3))
    y = ZeroArray.ones((4, 5))
    z = ZeroArray.zeros((2, 3, 4))

    assert_equal_rank([])
    assert_equal_rank([x, y])
    with pytest.raises(ValueError, match="must be a list or tuple"):
        assert_equal_rank(x)
    with pytest.raises(AssertionError, match="different ranks"):
        assert_equal_rank([x, z])

    assert_equal_shape([])
    assert_equal_shape([x, ZeroArray.ones((2, 3))])
    assert_equal_shape([x, z], dims=0)
    assert_equal_shape([x, z], dims=[0, 1])
    with pytest.raises(ValueError, match="must be a list or tuple"):
        assert_equal_shape(x)
    with pytest.raises(AssertionError, match="different shapes"):
        assert_equal_shape([x, y])
    with pytest.raises(ValueError, match="out of bounds"):
        assert_equal_shape([x, y], dims=5)
    with pytest.raises(AssertionError, match="out of bounds"):
        assert_equal_shape([z, x], dims=2)
    with pytest.raises(AssertionError, match="Dimension 0 mismatch"):
        assert_equal_shape([x, y], dims=0)

    assert_equal_shape_prefix([], 1)
    assert_equal_shape_prefix([x, z], 2)
    with pytest.raises(ValueError, match="must be a list or tuple"):
        assert_equal_shape_prefix(x, 1)
    with pytest.raises(AssertionError, match="smaller than prefix_len"):
        assert_equal_shape_prefix([x, z], 3)
    with pytest.raises(AssertionError, match="different shape prefixes"):
        assert_equal_shape_prefix([x, y], 1)

    assert_equal_shape_suffix([], 1)
    assert_equal_shape_suffix([x, y], 0)
    assert_equal_shape_suffix([ZeroArray.zeros((1, 3, 4)), z], 2)
    with pytest.raises(ValueError, match="must be a list or tuple"):
        assert_equal_shape_suffix(x, 1)
    with pytest.raises(AssertionError, match="smaller than suffix_len"):
        assert_equal_shape_suffix([x, z], 3)
    with pytest.raises(AssertionError, match="different shape suffixes"):
        assert_equal_shape_suffix([x, y], 1)

    assert_equal_size([])
    assert_equal_size([ZeroArray.zeros((2, 3)), ZeroArray.zeros((6,))])
    with pytest.raises(ValueError, match="must be a list or tuple"):
        assert_equal_size(x)
    with pytest.raises(AssertionError, match="different sizes"):
        assert_equal_size([x, y])


def test_assert_rank_shape_size_type() -> None:
    """Test pattern-matching assertions for rank, shape, size, and type including PyTree inputs."""
    x = ZeroArray.zeros((2, 3), dtype=DType.float32)
    y = ZeroArray.zeros((4, 5, 6), dtype=DType.int32)
    s = ZeroArray(1.0)

    assert_rank(x, 2)
    assert_rank(x, {1, 2})
    assert_rank(x, [1, 2])
    assert_rank([x, y], [2, 3])
    assert_rank([x, y], {2, 3})
    assert_rank([x, ZeroArray.ones((4, 5))], 2)
    assert_rank({"a": x, "b": y}, [2, 3])
    assert_rank({"a": x, "b": ZeroArray.ones((4, 5))}, 2)
    assert_rank([1, 2], [0, 0])

    with pytest.raises(AssertionError, match="Expected rank"):
        assert_rank(x, 3)
    with pytest.raises(ValueError, match="Length of inputs"):
        assert_rank([x, y], [2])
    with pytest.raises(AssertionError, match="does not match expected"):
        assert_rank([x, y], [2, 2])
    with pytest.raises(AssertionError, match="does not match expected"):
        assert_rank([x, y], 2)
    with pytest.raises(ValueError, match="Invalid expected_ranks"):
        assert_rank(10, [{1}])

    assert_shape(s, ())
    with pytest.raises(AssertionError, match="Expected scalar shape"):
        assert_shape(x, ())

    assert_shape(x, (2, 3))
    assert_shape(x, (2, None))
    assert_shape(x, (2, {3, 4}))
    assert_shape(x, (2, (3, 4)))
    assert_shape(x, ("B", "N"))
    assert_shape([x, ZeroArray.ones((2, 5))], [("B", 3), ("B", 5)])
    with pytest.raises(AssertionError, match="does not match expected pattern"):
        assert_shape([x, ZeroArray.ones((4, 5))], [("B", 3), ("B", 5)])
    assert_shape(y, (4, ...))
    assert_shape(y, (..., 6))
    assert_shape(y, (4, ..., 6))
    assert_shape([x, ZeroArray.ones((2, 3))], (2, 3))
    assert_shape([x, y], [(2, 3), (4, 5, 6)])
    assert_shape({"a": x, "b": y}, [(2, 3), (4, 5, 6)])

    with pytest.raises(ValueError, match="multiple Ellipsis"):
        assert_shape(y, (..., 5, ...))
    with pytest.raises(ValueError, match="Invalid shape dimension matcher"):
        assert_shape(x, (True, 3))
    with pytest.raises(ValueError, match="Invalid boolean in shape dimension matcher set"):
        assert_shape(x, ({True, 2}, 3))
    with pytest.raises(ValueError, match="Invalid shape dimension matcher tuple"):
        assert_shape(x, ((True, 2), 3))
    with pytest.raises(AssertionError, match="shorter than pattern"):
        assert_shape(x, (2, 3, ..., 4))
    with pytest.raises(AssertionError, match="prefix does not match"):
        assert_shape(y, (9, ..., 6))
    with pytest.raises(AssertionError, match="suffix does not match"):
        assert_shape(y, (4, ..., 9))
    with pytest.raises(AssertionError, match="rank does not match"):
        assert_shape(x, (2, 3, 4))
    with pytest.raises(AssertionError, match="does not match expected pattern"):
        assert_shape(x, (2, 9))
    with pytest.raises(AssertionError, match="does not match expected pattern"):
        assert_shape(x, (2, {8, 9}))
    with pytest.raises(ValueError, match="Length of inputs"):
        assert_shape([x, y], [(2, 3)])

    assert_size(x, 6)
    assert_size(x, ...)
    assert_size(x, {6, 12})
    assert_size(x, (6, 12))
    assert_size(x, (4, {6}))
    assert_size(x, (...,))
    assert_size([x, y], [6, 120])
    assert_size([x, y], [(6, 12), (100, 120)])
    assert_size([x, ZeroArray.ones((6,))], 6)
    assert_size({"a": x, "b": y}, [6, 120])

    with pytest.raises(AssertionError, match="Expected size"):
        assert_size(x, 10)
    with pytest.raises(AssertionError, match="Expected size"):
        assert_size(x, (4, {5}))
    with pytest.raises(AssertionError, match="Length of inputs"):
        assert_size([x, y], [6])
    with pytest.raises(AssertionError, match="does not match expected"):
        assert_size([x, y], [6, 99])
    with pytest.raises(AssertionError, match="does not match expected"):
        assert_size([x, y], [(6, 12), (99, 100)])
    with pytest.raises(AssertionError, match="does not match expected"):
        assert_size([x, y], 6)

    assert_type(1, int)
    assert_type(1.0, DType.float32)
    assert_type(True, DType.bool)
    assert_type(1, DType.int32)
    assert_type(1, [int, float])
    assert_type(x, DType.float32)
    assert_type(x, float)
    assert_type(x, (DType.float32, DType.float64))
    assert_type([x, y], [DType.float32, DType.int32])
    assert_type({"a": x, "b": y}, [DType.float32, DType.int32])
    assert_type([x, ZeroArray.ones((2,), dtype=DType.float32)], DType.float32)

    with pytest.raises(AssertionError, match="Expected type"):
        assert_type(1, float)
    with pytest.raises(AssertionError, match="Expected type"):
        assert_type(x, DType.int32)
    with pytest.raises(AssertionError, match="Length of inputs"):
        assert_type([x, y], [DType.float32])
    with pytest.raises(AssertionError, match="does not match expected"):
        assert_type([x, y], [DType.float32, DType.float32])
    with pytest.raises(AssertionError, match="does not match expected"):
        assert_type([x, y], DType.float32)


def test_cross_ecosystem_tensor_assertions() -> None:
    """Test tensor assertions on zero_jax, ml_switcheroo_compiler, and structural protocol objects."""
    j_arr = jnp.zeros((2, 3, 4), dtype="float32")
    assert isinstance(j_arr, jnp.ndarray)
    c_ten = CompilerTensor(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
        TensorConfig(shape=(2, 4), dtype=CompilerDType.float32),
    )
    p_var = _VariableLeafStub(j_arr)

    assert_shape(j_arr, (2, 3, 4))
    assert_shape(c_ten, (2, 4))
    assert_shape(p_var, (2, 3, 4))

    assert_rank(j_arr, 3)
    assert_rank(c_ten, 2)
    assert_rank(p_var, 3)

    assert_type(j_arr, DType.float32)
    assert_type(c_ten, CompilerDType.float32)
    assert_type(c_ten, [CompilerDType.int32, CompilerDType.float32])
    assert_type(p_var, DType.float32)

    assert_axis_dimension(j_arr, 0, 2)
    assert_axis_dimension(c_ten, 1, 4)
    assert_axis_dimension(p_var, 2, 4)

    assert_is_broadcastable(j_arr.shape, (1, 3, 4))
    assert_is_broadcastable(c_ten.shape, (2, 1))

    shm_arr = _MetadataArrayStub((2, 3), "float32")
    shm_0d = _MetadataArrayStub((), "float32")
    assert_shape(shm_arr, (2, 3))
    assert_type(shm_arr, DType.float32)

    with pytest.raises(ValueError, match=r"\[Chex\] Assertion failed: shape mismatch on batch 4"):
        assert_shape(
            ZeroArray.zeros((2, 3)),
            (4, 3),
            custom_message="shape mismatch on batch {}",
            custom_message_format_vars=(4,),
            include_default_message=False,
            exception_type=ValueError,
        )

    # Test bidirectional ZeroArray <-> zero_jax.numpy.ndarray, CompilerTensor, and NestedToListArrayProtocol
    from zero_chex.types import is_array, is_scalar

    assert is_array(shm_arr)
    assert is_scalar(shm_0d)
    assert not is_scalar(shm_arr)

    z2d = ZeroArray([[1.0, 2.0], [3.0, 4.0]])
    assert z2d.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    j_from_z = z2d.to_jax_array()
    assert j_from_z.shape == (2, 2)
    assert z2d == j_from_z
    z_roundtrip = ZeroArray.from_jax_array(j_from_z)
    assert z_roundtrip == z2d
    z_from_ct = ZeroArray(c_ten)
    assert z_from_ct.shape == (2, 4)
    z_from_ct0 = ZeroArray(ensure_tensor(7.0))
    assert z_from_ct0.shape == ()
    z_from_z = ZeroArray(z2d)
    assert z_from_z == z2d
    z0d = ZeroArray(jnp.array(3.0))
    assert z0d.tolist() == 3.0
    assert z0d.to_jax_array().shape == ()
    z_empty = ZeroArray([], shape=(0, 2), dtype=int)
    assert z_empty.tolist() == []
    assert z_empty.to_jax_array().shape == (0, 2)
    assert ZeroArray(True, dtype=bool).to_jax_array().shape == ()
    assert ZeroArray(1 + 2j, dtype=complex).to_jax_array().shape == ()
    assert ZeroArray(1.0, dtype=_CustomDTypeName("float32")).to_jax_array().shape == ()

    sa = _SerializedBufferStub([[1.0, 2.0], [3.0, 4.0]], shape=(2, 2), dtype="float32")
    sa0 = _SerializedBufferStub(2.0, shape=(), dtype="float32")
    assert ZeroArray(sa0).tolist() == 2.0
    assert is_array(sa)
    assert is_scalar(sa0)
    assert not is_scalar(sa)
    assert_shape(sa, (2, 2))
    assert_rank(sa, 2)
    assert_size(sa, 4)
    assert_type(sa, "float32")
    assert z2d == sa


def test_eager_ir_and_aot_symbolic_shape_rank_assertions() -> None:
    """Verify eager chex IR telemetry, symbolic SymInt/SymNode shape matching, AoT emission, and runtime handlers."""
    from ml_switcheroo_compiler.interpreter.eager_ir import (
        eager_ir_audit_scope,
        get_eager_ir_proven_graphs,
        get_eager_ir_step_count,
    )
    from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph
    from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession
    from ml_switcheroo_ir import (
        LogicalNode,
        Ok,
        ProvenGraph,
        SymInt,
        SymNode,
        Valid,
        eliminate_dead_nodes,
        prove_acyclic_sorted,
        upgrade_to_schema_valid,
    )

    from zero_chex import disable_asserts, enable_asserts
    from zero_chex._src.asserts_internal import (
        _runtime_chex_assert_all_finite,
        _runtime_chex_assert_equal_shape,
        _runtime_chex_assert_rank,
        _runtime_chex_assert_shape,
        _runtime_dim_matches_attr,
        are_symbolic_dims_contradictory,
        dispatch_chex_ir_assertion,
        emit_chex_ir_assertion,
        extract_traced_proxy,
        get_concrete_leaf_shape,
        is_valid_shape_dim,
        normalize_shape_dim,
        traced_ir_assertions_scope,
        try_leaf_to_eager_compiler_tensor,
    )
    from zero_chex.assertions import _shapes_compatible
    from zero_chex.types import ShapeDim, is_array

    class _SymbolicTupleShapeStub:
        """ShapeOnlyProtocol stub exposing symbolic or invalid shape tuples."""

        def __init__(self, dims: tuple[ShapeDim, ...]) -> None:
            """Initialize symbolic shape stub.

            Args:
                dims: Tuple of concrete or symbolic dimensions.
            """
            self._dims = dims

        @property
        def shape(self) -> tuple[ShapeDim, ...]:
            """Return symbolic shape tuple."""
            return self._dims

    # 1. Eager mode IR telemetry for assert_rank, assert_shape, and assert_equal_shape (including >16 chunking)
    ez = ZeroArray.zeros((2, 3), dtype=DType.float32)
    with eager_ir_audit_scope():
        assert_rank(ez, 2)
        assert get_eager_ir_step_count() > 0
        rank_graphs = get_eager_ir_proven_graphs()
        assert any(
            g.ordered_nodes[0].domain == "chex" and g.ordered_nodes[0].op_type == "AssertRank" for g in rank_graphs
        )

    with eager_ir_audit_scope():
        assert_shape(ez, (2, 3))
        assert get_eager_ir_step_count() > 0
        shape_graphs = get_eager_ir_proven_graphs()
        assert any(
            g.ordered_nodes[0].domain == "chex" and g.ordered_nodes[0].op_type == "AssertShape" for g in shape_graphs
        )

    with eager_ir_audit_scope():
        eighteen_eager = [ZeroArray.zeros((2, 3), dtype=DType.float32) for _ in range(18)]
        assert_equal_shape(eighteen_eager)
        assert get_eager_ir_step_count() == 2

    # Single-element assert_equal_shape does not emit a binary/variadic AssertEqualShape step
    assert dispatch_chex_ir_assertion("AssertEqualShape", [ez]) is None

    # 2. Symbolic dimension normalization, validation, polynomial contradiction, and shape extraction helpers
    sym_b = SymInt("B")
    sym_c4 = SymInt(4)
    node_b = SymNode.to_node("B")
    node_c6 = SymNode.to_node(6)

    assert normalize_shape_dim(3) == 3
    assert normalize_shape_dim(sym_c4) == 4
    assert normalize_shape_dim(sym_b) == sym_b
    assert normalize_shape_dim(node_c6) == 6
    assert normalize_shape_dim(node_b) == node_b
    assert normalize_shape_dim(" 8 ") == 8
    assert normalize_shape_dim("batch") == "batch"

    assert is_valid_shape_dim(True) is False
    assert is_valid_shape_dim(-1) is False
    assert is_valid_shape_dim(0) is True
    assert is_valid_shape_dim("   ") is False
    assert is_valid_shape_dim("B") is True
    assert is_valid_shape_dim(sym_b) is True

    assert are_symbolic_dims_contradictory("?", "B") is False
    assert are_symbolic_dims_contradictory(sym_b // 2, sym_b) is False
    assert are_symbolic_dims_contradictory(sym_b, SymInt("N")) is False
    assert are_symbolic_dims_contradictory(sym_b, sym_b) is False
    assert are_symbolic_dims_contradictory(sym_b, sym_b + 1) is True
    assert _shapes_compatible((2, 3), (2, 3, 4)) is False

    inert_proxy = ProxyTensor("inert_x", ("B", "4"), dtype="float32")
    assert is_array(inert_proxy)
    assert _get_shape(inert_proxy) == ("B", 4)
    assert _get_shape(_SymbolicTupleShapeStub(("B", 4))) == ("B", 4)
    assert _get_shape(_SymbolicTupleShapeStub((True, -1))) == ()
    assert _get_shape(LogicalNode(id="ln1", op_type="Relu", inputs=[], shape_metadata=("B", 4))) == ("B", 4)
    assert _get_shape(LogicalNode(id="ln2", op_type="Relu", inputs=[], shape_metadata=None)) == ()
    with pytest.raises(ValueError, match="Expected concrete integer dimensions"):
        get_concrete_leaf_shape(inert_proxy)

    inert_info = extract_traced_proxy(inert_proxy)
    assert inert_info is not None
    assert emit_chex_ir_assertion("AssertRank", [inert_info]) is None
    assert try_leaf_to_eager_compiler_tensor(inert_proxy) is None

    # 3. AoT TracerSession: symbolic matching, static trace-time rejection, >16 chunking, DCE survival, ProvenGraph
    with traced_ir_assertions_scope(True), TracerSession(name="ChexTensorAoT") as session:
        assert emit_chex_ir_assertion("AssertRank", []) is None
        assert dispatch_chex_ir_assertion("AssertRank", [42]) is None
        assert try_leaf_to_eager_compiler_tensor(ez) is None

        p_b4 = ProxyTensor("p_b4", (sym_b, 4), dtype="float32")
        p_b8 = CompilerTensor(
            ProxyTensor("p_b8", ("B", "8"), dtype="float32"),
            TensorConfig(shape=("B", 8), dtype=CompilerDType.float32),
        )
        p_jax = jnp.ndarray(
            CompilerTensor(
                ProxyTensor("p_jax", ("B", 4, 6), dtype="float32"),
                TensorConfig(shape=("B", 4, 6), dtype=CompilerDType.float32),
            )
        )

        # Valid symbolic & concrete assertions emitting chex::AssertRank, chex::AssertShape, chex::AssertEqualShape
        assert_rank(p_b4, 2)
        assert_rank(p_b4, [2, 3])
        assert_rank([p_b4, p_jax], [(1, 2), {2, 3}])
        assert_rank([p_b4, p_b8], 2)

        assert_shape(p_b4, (sym_b, None))
        assert_shape(p_b4, (SymInt(2), {4, 8}))
        assert_shape(p_b4, ("B", (4, 8)))
        assert_shape(p_jax, ("B", ..., 6))
        assert_shape([p_b4, p_b8], [("B", 4), ("B", 8)])
        assert_shape([p_b4, ZeroArray.zeros((2, 4))], ("B", 4))

        assert_axis_dimension(p_b4, 0, 2)
        assert_axis_dimension(p_b4, 1, 4)
        assert_axis_dimension_gt(p_b4, 0, 1)
        assert_axis_dimension_gt(p_b4, 1, 2)

        assert_equal_shape([p_b4, ZeroArray.zeros((2, 4))])
        assert_equal_shape([ZeroArray.zeros((2, 4)), p_b4])
        assert_equal_shape([p_b4, ProxyTensor("p_n4", ("N", 4), dtype="float32")])
        assert_equal_shape([p_b4, p_b8], dims=0)
        assert_equal_shape_prefix([p_b4, p_jax], 2)
        assert_equal_shape_suffix([p_b4, ZeroArray.zeros((3, 4))], 1)

        # Chunking >16 ProxyTensor operands across two chex::AssertEqualShape nodes (max_inputs=16)
        many_proxies = [ProxyTensor(f"mp_{idx}", ("B", 4), dtype="float32") for idx in range(18)]
        assert_equal_shape(many_proxies)

        # Immediate trace-time rejection of statically incompatible ranks, concrete dims, or affine contradictions
        with pytest.raises(AssertionError, match="Expected rank"):
            assert_rank(p_b4, 3)
        with pytest.raises(AssertionError, match="does not match expected pattern"):
            assert_shape(p_b4, ("B", 9))
        with pytest.raises(AssertionError, match="does not match expected pattern"):
            assert_shape(p_b4, (-1, 4))
        with pytest.raises(AssertionError, match="does not match expected pattern"):
            assert_shape(p_b4, ({-2, -1}, 4))
        with pytest.raises(AssertionError, match="equal to -1"):
            assert_axis_dimension(p_b4, 0, -1)
        with pytest.raises(AssertionError, match="equal to 9"):
            assert_axis_dimension(p_b4, 1, 9)
        with pytest.raises(AssertionError, match="different shapes"):
            assert_equal_shape([ZeroArray.zeros((2, 3)), ZeroArray.zeros((2, 3, 4))])
        with pytest.raises(AssertionError, match="different shapes"):
            assert_equal_shape([p_b4, ZeroArray.zeros((2, 4)), ZeroArray.zeros((8, 4))])
        with pytest.raises(AssertionError, match="Dimension 0 mismatch"):
            assert_equal_shape([p_b4, ZeroArray.zeros((2, 9)), ZeroArray.zeros((8, 9))], dims=0)

        p_plus1 = ProxyTensor("p_plus1", (sym_b + 1, 4), dtype="float32")
        with pytest.raises(AssertionError, match="different shapes"):
            assert_equal_shape([p_b4, p_plus1])
        with pytest.raises(AssertionError, match="does not match expected pattern"):
            assert_shape([p_b4, p_plus1], [("K", 4), ("K", 4)])

        session.graph.outputs = ["p_b4"]

    cleaned_graph = eliminate_dead_nodes(session.graph)
    chex_ops = [n.op_type for n in cleaned_graph.nodes.values() if n.domain == "chex"]
    assert "AssertRank" in chex_ops
    assert "AssertShape" in chex_ops
    assert chex_ops.count("AssertEqualShape") >= 5

    acyclic_res = prove_acyclic_sorted(cleaned_graph)
    assert isinstance(acyclic_res, Ok)
    schema_res = upgrade_to_schema_valid(acyclic_res.value)
    assert isinstance(schema_res, Valid)
    proven_aot = schema_res.value
    assert isinstance(proven_aot, ProvenGraph)

    # Execute proven AoT graph with concrete B=2 tensors
    ct_2x4 = CompilerTensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], TensorConfig(shape=(2, 4), dtype="float32"))
    ct_2x8 = CompilerTensor([[0.0] * 8, [1.0] * 8], TensorConfig(shape=(2, 8), dtype="float32"))
    ct_2x4x6 = CompilerTensor([[[1.0] * 6] * 4] * 2, TensorConfig(shape=(2, 4, 6), dtype="float32"))
    eval_inputs: dict[str, CompilerTensor] = {
        "p_b4": ct_2x4,
        "p_b8": ct_2x8,
        "p_jax": ct_2x4x6,
        "p_n4": ct_2x4,
    }
    for idx in range(18):
        eval_inputs[f"mp_{idx}"] = ct_2x4
    eval_res = evaluate_graph(proven_aot, eval_inputs)
    assert "p_b4" in eval_res

    # 4. Exhaustive runtime handler coverage for AssertAllFinite, AssertRank, AssertShape, and AssertEqualShape
    assert _runtime_chex_assert_all_finite(None) is None
    assert _runtime_chex_assert_rank(None) is None
    assert _runtime_chex_assert_shape(None) is None
    assert _runtime_chex_assert_equal_shape(None) is None
    assert _runtime_chex_assert_equal_shape(None, ct_2x4) is ct_2x4

    assert _runtime_chex_assert_rank(None, ct_2x4, expected_ranks=2) is ct_2x4
    assert _runtime_chex_assert_rank(None, ct_2x4, expected_ranks=[1, 2]) is ct_2x4
    assert _runtime_chex_assert_rank(None, ct_2x4) is ct_2x4
    with pytest.raises(AssertionError, match="Expected rank 3"):
        _runtime_chex_assert_rank(None, ct_2x4, expected_ranks=3)
    with pytest.raises(AssertionError, match="Expected rank in"):
        _runtime_chex_assert_rank(None, ct_2x4, expected_ranks=[1, 3])

    assert _runtime_dim_matches_attr(2, True, {}) is False
    assert _runtime_chex_assert_shape(None, ct_2x4) is ct_2x4
    assert _runtime_chex_assert_shape(None, ct_2x4x6, expected_shapes=[2, "..."]) is ct_2x4x6
    assert _runtime_chex_assert_shape(None, ct_2x4x6, expected_shapes=[2, "...", 6]) is ct_2x4x6
    assert _runtime_chex_assert_shape(None, ct_2x4, expected_shapes=["B", [4, 8]]) is ct_2x4
    assert (
        _runtime_chex_assert_shape(
            None, CompilerTensor([[1.0, 2.0], [3.0, 4.0]], TensorConfig(shape=(2, 2))), expected_shapes=["B", "B"]
        )
        is not None
    )
    with pytest.raises(AssertionError, match="shorter than expected pattern"):
        _runtime_chex_assert_shape(None, ct_2x4, expected_shapes=[2, 4, "...", 6])
    with pytest.raises(AssertionError, match="prefix does not match"):
        _runtime_chex_assert_shape(None, ct_2x4x6, expected_shapes=[9, "...", 6])
    with pytest.raises(AssertionError, match="suffix does not match"):
        _runtime_chex_assert_shape(None, ct_2x4x6, expected_shapes=[2, "...", 9])
    with pytest.raises(AssertionError, match="rank does not match"):
        _runtime_chex_assert_shape(None, ct_2x4, expected_shapes=[2, 4, 6])
    with pytest.raises(AssertionError, match="does not match expected"):
        _runtime_chex_assert_shape(None, ct_2x4, expected_shapes=["B", "B"])

    assert _runtime_chex_assert_equal_shape(None, ct_2x4, ct_2x4) is ct_2x4
    assert _runtime_chex_assert_equal_shape(None, ct_2x4, ct_2x8, dims=[0]) is ct_2x4
    with pytest.raises(AssertionError, match="different shapes"):
        _runtime_chex_assert_equal_shape(None, ct_2x4, ct_2x8)
    with pytest.raises(AssertionError, match="different shapes along dims"):
        _runtime_chex_assert_equal_shape(None, ct_2x4, ct_2x8, dims=[1])
    with pytest.raises(AssertionError, match="different shapes along dims"):
        _runtime_chex_assert_equal_shape(None, ct_2x4x6, ct_2x4, dims=[2])

    disable_asserts()
    try:
        nan_1d = CompilerTensor([float("nan")], TensorConfig(shape=(1,), dtype="float32"))
        assert _runtime_chex_assert_all_finite(None, nan_1d) is nan_1d
        assert _runtime_chex_assert_rank(None, ct_2x4, expected_ranks=99) is ct_2x4
        assert _runtime_chex_assert_shape(None, ct_2x4, expected_shapes=[99]) is ct_2x4
        assert _runtime_chex_assert_equal_shape(None, ct_2x4, ct_2x8) is ct_2x4
    finally:
        enable_asserts()
