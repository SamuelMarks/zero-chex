"""Shape, rank, axis dimension, size, dtype, broadcast, and divisibility assertions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TypeAlias, TypeGuard, Union

from ml_switcheroo_ir import (
    AttributeValue,
    Err,
    Ok,
    Result,
    ShapeMismatchError,
    SymInt,
    SymNode,
    broadcast_shapes,
)

from zero_chex._algebra.errors import (
    AxisDimensionDomainFault,
    ShapeRankDomainFault,
    ZeroChexDomainError,
    raise_chex_boundary,
    raise_chex_domain_error,
)
from zero_chex._algebra.identifiers import validate_axis_index
from zero_chex._src.asserts_internal import (
    are_asserts_enabled,
    are_symbolic_dims_contradictory,
    dispatch_chex_ir_assertion,
    normalize_shape_dim,
)
from zero_chex._src.asserts_internal import (
    dtypes_match as _dtypes_match,
)
from zero_chex._src.asserts_internal import (
    get_leaf_shape as _get_shape,
)
from zero_chex._src.asserts_internal import (
    get_leaf_size as _get_size,
)
from zero_chex._src.asserts_internal import (
    get_leaf_type as _get_type,
)
from zero_chex._src.asserts_internal import (
    raise_chex_error as _raise_chex_error,
)
from zero_chex._src.tree_util import _CUSTOM_PYTREE_NODES, tree_leaves
from zero_chex.types import (
    ArrayDType,
    ArrayProtocol,
    ArrayTree,
    CompilerDType,
    CompilerTensor,
    DType,
    DTypeLikeProtocol,
    EllipsisType,
    JaxNdarray,
    MappableDataclassProtocol,
    NamedTuplePyTreeProtocol,
    ProxyTensor,
    PyTree,
    Scalar,
    ShapeDim,
    ShapeOnlyProtocol,
    StateMappingProtocol,
    TDimMatcher,
    TShapeMatcher,
)


def _get_rank(x: PyTree) -> int:
    """Compute the rank (number of dimensions) of an array-like object.

    Args:
        x: The array, sequence, or scalar to inspect.

    Returns:
        Integer rank of x.
    """
    return len(_get_shape(x))


def _is_pytree_container(inputs: ArrayTree) -> bool:
    """Determine whether inputs is a PyTree container or sequence of multiple array/scalar leaves.

    Args:
        inputs: Input argument passed to assert_rank, assert_shape, assert_size, or assert_type.

    Returns:
        True if inputs is a Mapping, custom PyTree container protocol, or non-empty list/tuple.
    """
    if (
        isinstance(
            inputs,
            (
                Mapping,
                MappableDataclassProtocol,
                NamedTuplePyTreeProtocol,
                StateMappingProtocol,
            ),
        )
        or type(inputs) in _CUSTOM_PYTREE_NODES
    ):
        return True
    return isinstance(inputs, (list, tuple)) and len(inputs) > 0


def _is_input_sequence(inputs: Sequence[ArrayTree] | ArrayTree) -> TypeGuard[Sequence[ArrayTree]]:
    """Determine whether inputs is a valid sequence of arrays for assert_equal_* functions.

    Args:
        inputs: Candidate sequence of arrays.

    Returns:
        True if inputs is a non-string, non-array Sequence (e.g., list, tuple, custom Sequence).
    """
    if isinstance(
        inputs,
        (str, bytes, ArrayProtocol, CompilerTensor, ProxyTensor, JaxNdarray, ShapeOnlyProtocol),
    ):
        return False
    return isinstance(inputs, Sequence)


def _serialize_rank_spec_attr(
    spec: int | set[int] | Sequence[int | set[int] | Sequence[int]],
) -> AttributeValue:
    """Convert an ``assert_rank`` rank specification into a JSON-safe IR ``AttributeValue``.

    Args:
        spec: Integer rank, set of allowed ranks, or nested sequence of rank specifications.

    Returns:
        JSON-safe ``AttributeValue`` representation (converting Python sets to sorted lists).
    """
    if isinstance(spec, int):
        return spec
    if isinstance(spec, set):
        return sorted(spec)
    return [_serialize_rank_spec_attr(elem) for elem in spec]


def _serialize_dim_matcher_attr(matcher: TDimMatcher) -> AttributeValue:
    """Convert a single ``TDimMatcher`` token into a JSON-safe IR ``AttributeValue``.

    Args:
        matcher: Dimension matcher token.

    Returns:
        JSON-safe ``AttributeValue`` token for ``chex::AssertShape``.
    """
    if matcher is None:
        return "*"
    if isinstance(matcher, EllipsisType):
        return "..."
    if isinstance(matcher, int) and not isinstance(matcher, bool):
        return matcher
    if isinstance(matcher, set):
        return sorted(matcher)
    if isinstance(matcher, tuple):
        return list(matcher)
    return str(matcher)


def _serialize_shape_pattern_attr(pattern: Sequence[TDimMatcher]) -> list[AttributeValue]:
    """Convert a normalized shape matcher sequence into a JSON-safe IR attribute list.

    Args:
        pattern: Sequence of ``TDimMatcher`` tokens.

    Returns:
        List of JSON-safe ``AttributeValue`` tokens.
    """
    return [_serialize_dim_matcher_attr(tok) for tok in pattern]


def _dims_compatible_with_witness(lhs: ShapeDim, rhs: ShapeDim) -> tuple[bool, ShapeDim]:
    """Check compatibility of two concrete or symbolic dimensions and return the refined witness.

    Args:
        lhs: Left concrete or symbolic dimension.
        rhs: Right concrete or symbolic dimension.

    Returns:
        Pair ``(is_compatible, refined_witness_dim)`` preferring concrete integers over symbols.
    """
    nl = normalize_shape_dim(lhs)
    nr = normalize_shape_dim(rhs)
    if isinstance(nl, int) and not isinstance(nl, bool) and isinstance(nr, int) and not isinstance(nr, bool):
        return nl == nr, nl
    if isinstance(nl, int) and not isinstance(nl, bool):
        return nl >= 0, nl
    if isinstance(nr, int) and not isinstance(nr, bool):
        return nr >= 0, nr
    if are_symbolic_dims_contradictory(nl, nr):
        return False, nl
    return True, nl


def _shapes_compatible(lhs: Sequence[ShapeDim], rhs: Sequence[ShapeDim]) -> bool:
    """Check whether two shape tuples have identical rank and non-contradictory dimensions.

    Args:
        lhs: First concrete or symbolic shape sequence.
        rhs: Second concrete or symbolic shape sequence.

    Returns:
        True if ranks match and every axis pair is compatible.
    """
    if len(lhs) != len(rhs):
        return False
    return all(_dims_compatible_with_witness(a, b)[0] for a, b in zip(lhs, rhs, strict=False))


def assert_equal(
    first: PyTree,
    second: PyTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that two objects or values are equal.

    Args:
        first: The first value to compare.
        second: The second value to compare.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If assertions are enabled and first != second.
    """
    if not are_asserts_enabled():
        return
    if first != second:
        _raise_chex_error(
            f"Assertion failed: {first!r} != {second!r}",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_exactly_one_is_none(
    first: PyTree,
    second: PyTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that one and only one of the two arguments is None.

    Args:
        first: The first argument to check.
        second: The second argument to check.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If both arguments are None or neither is None.
    """
    if not are_asserts_enabled():
        return
    if (first is None) == (second is None):
        _raise_chex_error(
            f"One and exactly one of ({first!r}, {second!r}) must be None.",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_not_both_none(
    first: PyTree,
    second: PyTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that at least one of the two arguments is not None.

    Args:
        first: The first argument to check.
        second: The second argument to check.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If both first and second are None.
    """
    if not are_asserts_enabled():
        return
    if first is None and second is None:
        _raise_chex_error(
            "At least one of the arguments must be different from None.",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_is_broadcastable(
    shape_a: Sequence[ShapeDim],
    shape_b: Sequence[ShapeDim],
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that two shape tuples are compatible under NumPy/IR broadcasting rules.

    Args:
        shape_a: First shape sequence of integers.
        shape_b: Second shape sequence of integers.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If shape_a and shape_b cannot be broadcast together.
    """
    if not are_asserts_enabled():
        return
    try:
        broadcast_shapes(tuple(shape_a), tuple(shape_b))
    except (ShapeMismatchError, ValueError):
        _raise_chex_error(
            f"Shapes {shape_a!r} and {shape_b!r} are not broadcastable.",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_is_divisible(
    numerator: int,
    denominator: int,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that numerator is an exact integer multiple of denominator.

    Args:
        numerator: Dividend integer.
        denominator: Divisor integer.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If denominator is 0 or numerator % denominator != 0.
    """
    if not are_asserts_enabled():
        return
    if denominator == 0 or numerator % denominator != 0:
        _raise_chex_error(
            f"{numerator} is not divisible by {denominator}.",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_axis_dimension_comparator(
    tensor: ArrayTree,
    axis: int,
    pass_fn: Callable[[int], bool],
    error_string: str = "",
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that a specific axis of tensor satisfies a predicate pass_fn.

    Args:
        tensor: The array-like object to inspect.
        axis: The axis index (supports negative indexing).
        pass_fn: Predicate callable taking the integer dimension size and returning bool.
        error_string: Optional description included in the error message.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If axis is out of bounds or pass_fn(shape[axis]) returns False.
    """
    if not are_asserts_enabled():
        return
    shape = _get_shape(tensor)
    canon_axis = int(
        raise_chex_boundary(
            validate_axis_index(axis, len(shape)),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    )
    dim = normalize_shape_dim(shape[canon_axis])
    if isinstance(dim, int) and not isinstance(dim, bool):
        if not pass_fn(dim):
            raise_chex_domain_error(
                AxisDimensionDomainFault(
                    axis=axis,
                    ndim=len(shape),
                    actual_dim=dim,
                    expected_desc=error_string,
                ),
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
    wildcard_pat: list[AttributeValue] = ["*" for _ in shape]
    dispatch_chex_ir_assertion("AssertShape", [tensor], attributes={"expected_shapes": wildcard_pat})


def assert_axis_dimension(
    tensor: ArrayTree,
    axis: int,
    expected: int,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that a specific axis of tensor has dimension equal to expected.

    Args:
        tensor: The array-like object to inspect.
        axis: The axis index to check.
        expected: The expected integer size of the axis.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If axis is out of bounds or shape[axis] != expected.
    """
    if not are_asserts_enabled():
        return
    shape = _get_shape(tensor)
    canon_axis = int(
        raise_chex_boundary(
            validate_axis_index(axis, len(shape)),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    )
    dim = normalize_shape_dim(shape[canon_axis])
    is_bad_concrete = isinstance(dim, int) and not isinstance(dim, bool) and dim != expected
    if expected < 0 or is_bad_concrete:
        raise_chex_domain_error(
            AxisDimensionDomainFault(
                axis=axis,
                ndim=len(shape),
                actual_dim=dim,
                expected_desc=f"equal to {expected}",
            ),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    axis_pat: list[AttributeValue] = [expected if idx == canon_axis else "*" for idx in range(len(shape))]
    dispatch_chex_ir_assertion("AssertShape", [tensor], attributes={"expected_shapes": axis_pat})


def assert_axis_dimension_gt(
    tensor: ArrayTree,
    axis: int,
    val: int,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that a specific axis of tensor has dimension strictly greater than val.

    Args:
        tensor: The array-like object to inspect.
        axis: The axis index to check.
        val: Lower bound (exclusive) for the axis dimension.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If axis is out of bounds or shape[axis] <= val.
    """
    assert_axis_dimension_comparator(
        tensor,
        axis,
        lambda dim: dim > val,
        error_string=f"greater than {val}",
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )


def assert_axis_dimension_gteq(
    tensor: ArrayTree,
    axis: int,
    val: int,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that a specific axis of tensor has dimension greater than or equal to val.

    Args:
        tensor: The array-like object to inspect.
        axis: The axis index to check.
        val: Lower bound (inclusive) for the axis dimension.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If axis is out of bounds or shape[axis] < val.
    """
    assert_axis_dimension_comparator(
        tensor,
        axis,
        lambda dim: dim >= val,
        error_string=f"greater than or equal to {val}",
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )


def assert_axis_dimension_lt(
    tensor: ArrayTree,
    axis: int,
    val: int,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that a specific axis of tensor has dimension strictly less than val.

    Args:
        tensor: The array-like object to inspect.
        axis: The axis index to check.
        val: Upper bound (exclusive) for the axis dimension.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If axis is out of bounds or shape[axis] >= val.
    """
    assert_axis_dimension_comparator(
        tensor,
        axis,
        lambda dim: dim < val,
        error_string=f"less than {val}",
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )


def assert_axis_dimension_lteq(
    tensor: ArrayTree,
    axis: int,
    val: int,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that a specific axis of tensor has dimension less than or equal to val.

    Args:
        tensor: The array-like object to inspect.
        axis: The axis index to check.
        val: Upper bound (inclusive) for the axis dimension.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If axis is out of bounds or shape[axis] > val.
    """
    assert_axis_dimension_comparator(
        tensor,
        axis,
        lambda dim: dim <= val,
        error_string=f"less than or equal to {val}",
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )


def assert_equal_rank(
    inputs: Sequence[ArrayTree] | ArrayTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that all arrays in inputs have the same rank.

    Args:
        inputs: Sequence of array-like objects to compare.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        ValueError: If inputs is not a list or tuple.
        Exception: If any array has a rank differing from the first array.
    """
    if not are_asserts_enabled():
        return
    if not _is_input_sequence(inputs):
        raise ValueError("inputs must be a list or tuple of arrays.")
    if not inputs:
        return
    ref_rank = _get_rank(inputs[0])
    for item in inputs[1:]:
        if _get_rank(item) != ref_rank:
            _raise_chex_error(
                f"Arrays have different ranks: {[_get_rank(t) for t in inputs]}.",
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )


def assert_equal_shape(
    inputs: Sequence[ArrayTree] | ArrayTree,
    dims: int | Sequence[int] | None = None,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that all arrays in inputs have identical shape, or match along dims.

    Args:
        inputs: Sequence of array-like objects to compare.
        dims: Optional axis index or sequence of axis indices to compare.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        ValueError: If inputs is not a list/tuple or dims is out of bounds for inputs[0].
        Exception: If shapes (or specified dimensions) do not match across inputs.
    """
    if not are_asserts_enabled():
        return
    if not _is_input_sequence(inputs):
        raise ValueError("inputs must be a list or tuple of arrays.")
    if not inputs:
        return
    if dims is None:
        witness = list(_get_shape(inputs[0]))
        for item in inputs[1:]:
            cur_shape = _get_shape(item)
            if len(cur_shape) != len(witness):
                _raise_chex_error(
                    f"Arrays have different shapes: {[_get_shape(t) for t in inputs]}.",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
            for ax_idx, (w_dim, cur_dim) in enumerate(zip(witness, cur_shape, strict=False)):
                ok, refined = _dims_compatible_with_witness(w_dim, cur_dim)
                if not ok:
                    _raise_chex_error(
                        f"Arrays have different shapes: {[_get_shape(t) for t in inputs]}.",
                        custom_message=custom_message,
                        custom_message_format_vars=custom_message_format_vars,
                        include_default_message=include_default_message,
                        exception_type=exception_type,
                    )
                witness[ax_idx] = refined
        dispatch_chex_ir_assertion("AssertEqualShape", list(inputs))
    else:
        dim_list = [dims] if isinstance(dims, int) else list(dims)
        shape0 = _get_shape(inputs[0])
        if any(d >= len(shape0) or d < -len(shape0) for d in dim_list):
            raise ValueError(f"dims {dim_list} out of bounds for shape {shape0}.")
        witness_dims = [shape0[d] for d in dim_list]
        for item in inputs[1:]:
            st = _get_shape(item)
            if any(d >= len(st) or d < -len(st) for d in dim_list):
                _raise_chex_error(
                    f"dims {dim_list} out of bounds for shape {st}.",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
            for k_idx, (d, expected_val) in enumerate(zip(dim_list, witness_dims, strict=False)):
                ok, refined = _dims_compatible_with_witness(expected_val, st[d])
                if not ok:
                    _raise_chex_error(
                        f"Dimension {d} mismatch: expected {expected_val}, got {st[d]}.",
                        custom_message=custom_message,
                        custom_message_format_vars=custom_message_format_vars,
                        include_default_message=include_default_message,
                        exception_type=exception_type,
                    )
                witness_dims[k_idx] = refined
        dispatch_chex_ir_assertion("AssertEqualShape", list(inputs), attributes={"dims": dim_list})


def assert_equal_shape_prefix(
    inputs: Sequence[ArrayTree] | ArrayTree,
    prefix_len: int,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that the leading prefix_len dimensions of all inputs are equal.

    Args:
        inputs: Sequence of array-like objects to compare.
        prefix_len: Number of leading dimensions to compare.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        ValueError: If inputs is not a list or tuple.
        Exception: If any array has rank < prefix_len or its prefix differs.
    """
    if not are_asserts_enabled():
        return
    if not _is_input_sequence(inputs):
        raise ValueError("inputs must be a list or tuple of arrays.")
    if not inputs:
        return
    shapes = [_get_shape(t) for t in inputs]
    if any(len(s) < prefix_len for s in shapes):
        _raise_chex_error(
            f"At least one shape has rank smaller than prefix_len={prefix_len}: {shapes}",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    prefix = list(shapes[0][:prefix_len])
    for s in shapes[1:]:
        for idx, (w_dim, cur_dim) in enumerate(zip(prefix, s[:prefix_len], strict=False)):
            ok, refined = _dims_compatible_with_witness(w_dim, cur_dim)
            if not ok:
                _raise_chex_error(
                    f"Arrays have different shape prefixes of length {prefix_len}: {shapes}",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
            prefix[idx] = refined


def assert_equal_shape_suffix(
    inputs: Sequence[ArrayTree] | ArrayTree,
    suffix_len: int,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that the trailing suffix_len dimensions of all inputs are equal.

    Args:
        inputs: Sequence of array-like objects to compare.
        suffix_len: Number of trailing dimensions to compare.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        ValueError: If inputs is not a list or tuple.
        Exception: If any array has rank < suffix_len or its suffix differs.
    """
    if not are_asserts_enabled():
        return
    if not _is_input_sequence(inputs):
        raise ValueError("inputs must be a list or tuple of arrays.")
    if not inputs or suffix_len == 0:
        return
    shapes = [_get_shape(t) for t in inputs]
    if any(len(s) < suffix_len for s in shapes):
        _raise_chex_error(
            f"At least one shape has rank smaller than suffix_len={suffix_len}: {shapes}",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    suffix = list(shapes[0][-suffix_len:])
    for s in shapes[1:]:
        for idx, (w_dim, cur_dim) in enumerate(zip(suffix, s[-suffix_len:], strict=False)):
            ok, refined = _dims_compatible_with_witness(w_dim, cur_dim)
            if not ok:
                _raise_chex_error(
                    f"Arrays have different shape suffixes of length {suffix_len}: {shapes}",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
            suffix[idx] = refined


def assert_equal_size(
    inputs: Sequence[ArrayTree] | ArrayTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that all arrays in inputs have the same total element count.

    Args:
        inputs: Sequence of array-like objects to compare.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        ValueError: If inputs is not a list or tuple.
        Exception: If total element counts differ across inputs.
    """
    if not are_asserts_enabled():
        return
    if not _is_input_sequence(inputs):
        raise ValueError("inputs must be a list or tuple of arrays.")
    if not inputs:
        return
    ref_size = _get_size(inputs[0])
    for item in inputs[1:]:
        if _get_size(item) != ref_size:
            _raise_chex_error(
                f"Arrays have different sizes: {[_get_size(t) for t in inputs]}.",
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )


def _match_single_rank(
    actual_rank: int,
    spec: int | set[int] | Sequence[int | set[int] | Sequence[int]],
) -> bool:
    """Check whether actual_rank matches a rank specification.

    Args:
        actual_rank: Integer rank of the array.
        spec: Expected integer rank or collection of allowed integer ranks.

    Returns:
        True if actual_rank satisfies spec.
    """
    if isinstance(spec, int):
        return actual_rank == spec
    return actual_rank in spec


def assert_rank(
    inputs: ArrayTree,
    expected_ranks: int | set[int] | Sequence[int | set[int] | Sequence[int]],
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that input array(s) or PyTree leaves have rank matching expected_ranks.

    Args:
        inputs: Single array-like object, sequence of arrays, or PyTree of arrays.
        expected_ranks: Integer rank, set of allowed ranks, or sequence of per-input rank specs.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        ValueError: If expected_ranks is invalid or length mismatches inputs.
        Exception: If any input's rank does not match expected_ranks.
    """
    if not are_asserts_enabled():
        return
    if _is_pytree_container(inputs):
        items_list = (
            list(inputs)
            if isinstance(inputs, (list, tuple)) and not isinstance(inputs, NamedTuplePyTreeProtocol)
            else tree_leaves(inputs)
        )
        if isinstance(expected_ranks, (list, tuple)):
            if len(items_list) != len(expected_ranks):
                raise ValueError(
                    f"Length of inputs ({len(items_list)}) != length of expected_ranks ({len(expected_ranks)})."
                )
            for item, spec in zip(items_list, expected_ranks, strict=False):
                if not _match_single_rank(_get_rank(item), spec):
                    _raise_chex_error(
                        f"Rank {_get_rank(item)} does not match expected {spec}.",
                        custom_message=custom_message,
                        custom_message_format_vars=custom_message_format_vars,
                        include_default_message=include_default_message,
                        exception_type=exception_type,
                    )
            for item, spec in zip(items_list, expected_ranks, strict=False):
                dispatch_chex_ir_assertion(
                    "AssertRank",
                    [item],
                    attributes={"expected_ranks": _serialize_rank_spec_attr(spec)},
                )
            return
        for item in items_list:
            if not _match_single_rank(_get_rank(item), expected_ranks):
                _raise_chex_error(
                    f"Rank {_get_rank(item)} does not match expected {expected_ranks}.",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
        shared_rank_attr = _serialize_rank_spec_attr(expected_ranks)
        for item in items_list:
            dispatch_chex_ir_assertion(
                "AssertRank",
                [item],
                attributes={"expected_ranks": shared_rank_attr},
            )
        return

    r = _get_rank(inputs)
    if isinstance(expected_ranks, int):
        allowed: set[int] = {expected_ranks}
    elif isinstance(expected_ranks, set):
        allowed = expected_ranks
    elif all(isinstance(x, int) for x in expected_ranks):
        allowed = {int(x) for x in expected_ranks if isinstance(x, int)}
    else:
        raise ValueError(f"Invalid expected_ranks specification: {expected_ranks!r}")

    if r not in allowed:
        _raise_chex_error(
            f"Expected rank in {allowed}, got {r}.",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    dispatch_chex_ir_assertion(
        "AssertRank",
        [inputs],
        attributes={"expected_ranks": _serialize_rank_spec_attr(expected_ranks)},
    )


def _bind_symbolic_matcher(
    actual_dim: ShapeDim,
    sym_key: str,
    bindings: dict[str, ShapeDim] | None,
) -> bool:
    """Unify ``actual_dim`` against a symbolic dimension identifier ``sym_key`` in ``bindings``.

    Args:
        actual_dim: Normalized concrete ``int`` or symbolic ``ShapeDim``.
        sym_key: Symbolic variable identifier from the expected shape pattern.
        bindings: Optional mutable binding table shared across the assertion call.

    Returns:
        True if ``actual_dim`` is consistent with ``bindings[sym_key]``, False if statically contradictory.
    """
    if bindings is None:
        return True
    if sym_key not in bindings:
        bindings[sym_key] = actual_dim
        return True
    ok, refined = _dims_compatible_with_witness(bindings[sym_key], actual_dim)
    if ok:
        bindings[sym_key] = refined
    return ok


def _dim_matches(
    actual_dim: ShapeDim,
    matcher: TDimMatcher,
    bindings: dict[str, ShapeDim] | None = None,
) -> bool:
    """Check whether a single concrete or symbolic dimension satisfies a dimension matcher token.

    Args:
        actual_dim: Actual concrete ``int`` or symbolic (``str``, ``SymInt``, ``SymNode``) dimension.
        matcher: Expected ``int``, ``set[int]``, ``tuple[int, ...]``, symbolic ``str``/``SymInt``/``SymNode``,
            or ``None``.
        bindings: Optional dictionary tracking symbolic dimension bindings across a call.

    Returns:
        True if ``actual_dim`` satisfies ``matcher`` (or cannot be statically falsified when symbolic).
    """
    if matcher is None:
        return True
    if isinstance(matcher, EllipsisType):
        return False

    norm_actual = normalize_shape_dim(actual_dim)
    resolved_matcher: TDimMatcher = matcher
    if isinstance(matcher, (SymInt, SymNode)):
        norm_m = normalize_shape_dim(matcher)
        resolved_matcher = norm_m if isinstance(norm_m, int) and not isinstance(norm_m, bool) else str(norm_m)

    if isinstance(norm_actual, int) and not isinstance(norm_actual, bool):
        if isinstance(resolved_matcher, int) and not isinstance(resolved_matcher, bool):
            return norm_actual == resolved_matcher
        if isinstance(resolved_matcher, (set, tuple)):
            return norm_actual in resolved_matcher
        return _bind_symbolic_matcher(norm_actual, str(resolved_matcher), bindings)

    if isinstance(resolved_matcher, int) and not isinstance(resolved_matcher, bool):
        return resolved_matcher >= 0
    if isinstance(resolved_matcher, (set, tuple)):
        return any(m >= 0 for m in resolved_matcher)
    return _bind_symbolic_matcher(norm_actual, str(resolved_matcher), bindings)


def _match_single_shape_result(
    actual_shape: tuple[ShapeDim, ...],
    pattern: TShapeMatcher,
    bindings: dict[str, ShapeDim] | None = None,
) -> Result[ZeroChexDomainError, None]:
    """Purely validate that ``actual_shape`` matches a single shape matcher pattern.

    Args:
        actual_shape: Tuple of integer dimensions from the array.
        pattern: Sequence of dimension matchers (supporting at most one Ellipsis).
        bindings: Optional dictionary tracking symbolic dimension bindings.

    Returns:
        ``Ok(None)`` if ``actual_shape`` matches ``pattern``, else ``Err(ShapeRankDomainFault)``.

    Raises:
        ValueError: If pattern contains more than one Ellipsis.
    """
    pat_tuple = tuple(pattern)
    if pat_tuple == ():
        if actual_shape != ():
            return Err(
                ShapeRankDomainFault(
                    actual_shape=actual_shape,
                    expected_pattern="()",
                    operation=f"Expected scalar shape (), got {actual_shape}.",
                )
            )
        return Ok(None)

    ellipsis_indices = [i for i, tok in enumerate(pat_tuple) if tok is Ellipsis]
    if len(ellipsis_indices) > 1:
        raise ValueError(f"Shape pattern cannot contain multiple Ellipsis: {pat_tuple!r}")

    if len(ellipsis_indices) == 1:
        ell_idx = ellipsis_indices[0]
        prefix_pat = pat_tuple[:ell_idx]
        suffix_pat = pat_tuple[ell_idx + 1 :]
        if len(actual_shape) < len(prefix_pat) + len(suffix_pat):
            return Err(
                ShapeRankDomainFault(
                    actual_shape=actual_shape,
                    expected_pattern=repr(pat_tuple),
                    operation=f"Shape {actual_shape} is shorter than pattern {pat_tuple!r}.",
                )
            )
        for a, m in zip(actual_shape[: len(prefix_pat)], prefix_pat, strict=False):
            if not _dim_matches(a, m, bindings):
                return Err(
                    ShapeRankDomainFault(
                        actual_shape=actual_shape,
                        expected_pattern=repr(pat_tuple),
                        operation=f"Shape {actual_shape} prefix does not match pattern {pat_tuple!r}.",
                    )
                )
        if suffix_pat:
            for a, m in zip(actual_shape[-len(suffix_pat) :], suffix_pat, strict=False):
                if not _dim_matches(a, m, bindings):
                    return Err(
                        ShapeRankDomainFault(
                            actual_shape=actual_shape,
                            expected_pattern=repr(pat_tuple),
                            operation=f"Shape {actual_shape} suffix does not match pattern {pat_tuple!r}.",
                        )
                    )
        return Ok(None)

    if len(actual_shape) != len(pat_tuple):
        return Err(
            ShapeRankDomainFault(
                actual_shape=actual_shape,
                expected_pattern=repr(pat_tuple),
                operation=f"Shape {actual_shape} rank does not match expected pattern {pat_tuple!r}.",
            )
        )
    for a, m in zip(actual_shape, pat_tuple, strict=False):
        if not _dim_matches(a, m, bindings):
            return Err(
                ShapeRankDomainFault(
                    actual_shape=actual_shape,
                    expected_pattern=repr(pat_tuple),
                    operation=f"Shape {actual_shape} does not match expected pattern {pat_tuple!r}.",
                )
            )
    return Ok(None)


def _is_multi_shape_sequence(
    shapes: TShapeMatcher | Sequence[TShapeMatcher],
) -> TypeGuard[Sequence[TShapeMatcher]]:
    """Determine whether expected_shapes is a sequence of per-input shape matcher patterns.

    Args:
        shapes: Shape matcher or sequence of shape matchers.

    Returns:
        True if every element in shapes is itself a list or tuple shape pattern.
    """
    return (
        isinstance(shapes, (list, tuple))
        and len(shapes) > 0
        and all(isinstance(s, (list, tuple)) and not isinstance(s, set) for s in shapes)
    )


def _to_dim_matcher_list(
    raw_shape: TShapeMatcher | Sequence[TShapeMatcher],
) -> list[TDimMatcher]:
    """Convert a shape matcher sequence into a typed list of TDimMatcher tokens.

    Args:
        raw_shape: Shape matcher sequence.

    Returns:
        List of individual TDimMatcher elements.

    Raises:
        ValueError: If any token in raw_shape is not a valid dimension matcher.
    """
    result: list[TDimMatcher] = []
    for item in raw_shape:
        if item is None or item is Ellipsis or isinstance(item, (str, SymInt, SymNode)):
            result.append(item)
        elif isinstance(item, int) and not isinstance(item, bool):
            result.append(item)
        elif isinstance(item, set):
            if any(isinstance(x, bool) for x in item):
                raise ValueError(f"Invalid boolean in shape dimension matcher set: {item!r}")
            result.append(item)
        elif isinstance(item, tuple):
            if any(not isinstance(x, int) or isinstance(x, bool) for x in item):
                raise ValueError(f"Invalid shape dimension matcher tuple: {item!r}")
            int_tuple: tuple[int, ...] = tuple(x for x in item if isinstance(x, int))
            result.append(int_tuple)
        else:
            raise ValueError(f"Invalid shape dimension matcher token: {item!r}")
    return result


def assert_shape(
    inputs: ArrayTree,
    expected_shapes: TShapeMatcher | Sequence[TShapeMatcher] | None = None,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that input array(s) or PyTree leaves match the expected shape pattern(s).

    Args:
        inputs: Single array-like object, sequence of arrays, or PyTree of arrays.
        expected_shapes: Shape matcher tuple or sequence of per-input shape matcher tuples.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        ValueError: If multiple Ellipsis appear in a pattern, tokens are invalid, or lengths mismatch.
        Exception: If any array's shape fails to match its expected pattern.
    """
    if not are_asserts_enabled():
        return
    resolved_shapes: TShapeMatcher | Sequence[TShapeMatcher] = () if expected_shapes is None else expected_shapes
    bindings: dict[str, ShapeDim] = {}
    if _is_pytree_container(inputs):
        items_list = (
            list(inputs)
            if isinstance(inputs, (list, tuple)) and not isinstance(inputs, NamedTuplePyTreeProtocol)
            else tree_leaves(inputs)
        )
        if _is_multi_shape_sequence(resolved_shapes):
            if len(items_list) != len(resolved_shapes):
                raise ValueError(
                    f"Length of inputs ({len(items_list)}) != length of expected_shapes ({len(resolved_shapes)})."
                )
            parsed_pats = [_to_dim_matcher_list(pat) for pat in resolved_shapes]
            for item, pat_list in zip(items_list, parsed_pats, strict=False):
                raise_chex_boundary(
                    _match_single_shape_result(_get_shape(item), pat_list, bindings),
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
            for item, pat_list in zip(items_list, parsed_pats, strict=False):
                dispatch_chex_ir_assertion(
                    "AssertShape",
                    [item],
                    attributes={"expected_shapes": _serialize_shape_pattern_attr(pat_list)},
                )
            return
        single_pat = _to_dim_matcher_list(resolved_shapes)
        for item in items_list:
            raise_chex_boundary(
                _match_single_shape_result(_get_shape(item), single_pat, bindings),
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
        serialized_single = _serialize_shape_pattern_attr(single_pat)
        for item in items_list:
            dispatch_chex_ir_assertion(
                "AssertShape",
                [item],
                attributes={"expected_shapes": serialized_single},
            )
        return

    single_pattern = _to_dim_matcher_list(resolved_shapes)
    raise_chex_boundary(
        _match_single_shape_result(_get_shape(inputs), single_pattern, bindings),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )
    dispatch_chex_ir_assertion(
        "AssertShape",
        [inputs],
        attributes={"expected_shapes": _serialize_shape_pattern_attr(single_pattern)},
    )


SingleSizeMatcher: TypeAlias = int | set[int] | EllipsisType | Sequence[int | set[int] | EllipsisType]
SizeSpecElement: TypeAlias = Union[SingleSizeMatcher, Sequence[SingleSizeMatcher]]


def _match_single_size(
    actual_size: int,
    spec: SizeSpecElement,
) -> bool:
    """Check whether actual_size matches an expected size specification.

    Args:
        actual_size: Total number of elements in the array.
        spec: Expected integer size, set of sizes, or sequence of candidate sizes.

    Returns:
        True if actual_size matches spec.
    """
    if spec is Ellipsis:
        return True
    if isinstance(spec, int):
        return actual_size == spec
    if isinstance(spec, set):
        return actual_size in spec
    if Ellipsis in spec:
        return True
    for candidate in spec:
        if isinstance(candidate, int) and actual_size == candidate:
            return True
        if isinstance(candidate, set) and actual_size in candidate:
            return True
    return False


def assert_size(
    inputs: ArrayTree,
    expected_sizes: SizeSpecElement,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that input array(s) or PyTree leaves have total element count matching expected_sizes.

    Args:
        inputs: Single array-like object, sequence of arrays, or PyTree of arrays.
        expected_sizes: Integer size, set of allowed sizes, Ellipsis, or sequence of sizes.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If any input's total element count does not match expected_sizes.
    """
    if not are_asserts_enabled():
        return
    if _is_pytree_container(inputs):
        items_list = (
            list(inputs)
            if isinstance(inputs, (list, tuple)) and not isinstance(inputs, NamedTuplePyTreeProtocol)
            else tree_leaves(inputs)
        )
        if isinstance(expected_sizes, list) or (
            isinstance(expected_sizes, tuple) and any(isinstance(s, (list, tuple, set)) for s in expected_sizes)
        ):
            if len(items_list) != len(expected_sizes):
                _raise_chex_error(
                    f"Length of inputs ({len(items_list)}) != length of expected_sizes ({len(expected_sizes)}).",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
            for item, spec in zip(items_list, expected_sizes, strict=False):
                if not _match_single_size(_get_size(item), spec):
                    _raise_chex_error(
                        f"Size {_get_size(item)} does not match expected {spec}.",
                        custom_message=custom_message,
                        custom_message_format_vars=custom_message_format_vars,
                        include_default_message=include_default_message,
                        exception_type=exception_type,
                    )
            return
        for item in items_list:
            if not _match_single_size(_get_size(item), expected_sizes):
                _raise_chex_error(
                    f"Size {_get_size(item)} does not match expected {expected_sizes}.",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
        return

    s = _get_size(inputs)
    if not _match_single_size(s, expected_sizes):
        _raise_chex_error(
            f"Expected size {expected_sizes}, got {s}.",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def _match_single_type(
    item: PyTree,
    spec: ArrayDType | Sequence[ArrayDType | Sequence[ArrayDType]] | set[ArrayDType],
) -> bool:
    """Check whether item's dtype matches a single or collection of expected dtypes.

    Args:
        item: Array or scalar to check.
        spec: Expected dtype or collection of allowed dtypes.

    Returns:
        True if item's dtype matches spec.
    """
    actual_dt = _get_type(item)
    if isinstance(spec, (DType, CompilerDType, DTypeLikeProtocol, str, type)):
        return _dtypes_match(actual_dt, spec)
    return any(
        isinstance(candidate, (DType, CompilerDType, DTypeLikeProtocol, str, type))
        and _dtypes_match(actual_dt, candidate)
        for candidate in spec
    )


def assert_type(
    inputs: ArrayTree,
    expected_types: ArrayDType | Sequence[ArrayDType | Sequence[ArrayDType]] | set[ArrayDType],
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that input array(s), scalar(s), or PyTree leaves match expected_types.

    Args:
        inputs: Single array/scalar, sequence of arrays/scalars, or PyTree.
        expected_types: Expected dtype, collection of allowed dtypes, or per-input dtype specs.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If any input's dtype does not match expected_types.
    """
    if not are_asserts_enabled():
        return
    if _is_pytree_container(inputs):
        items_list = (
            list(inputs)
            if isinstance(inputs, (list, tuple)) and not isinstance(inputs, NamedTuplePyTreeProtocol)
            else tree_leaves(inputs)
        )
        if isinstance(expected_types, list):
            if len(items_list) != len(expected_types):
                _raise_chex_error(
                    f"Length of inputs ({len(items_list)}) != length of expected_types ({len(expected_types)}).",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
            for item, spec in zip(items_list, expected_types, strict=False):
                if not _match_single_type(item, spec):
                    _raise_chex_error(
                        f"Type {_get_type(item)!r} does not match expected {spec!r}.",
                        custom_message=custom_message,
                        custom_message_format_vars=custom_message_format_vars,
                        include_default_message=include_default_message,
                        exception_type=exception_type,
                    )
            return
        for item in items_list:
            if not _match_single_type(item, expected_types):
                _raise_chex_error(
                    f"Type {_get_type(item)!r} does not match expected {expected_types!r}.",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
        return

    if not _match_single_type(inputs, expected_types):
        _raise_chex_error(
            f"Expected type {expected_types!r}, got {_get_type(inputs)!r}.",
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


__all__ = [
    "SizeSpecElement",
    "assert_axis_dimension",
    "assert_axis_dimension_comparator",
    "assert_axis_dimension_gt",
    "assert_axis_dimension_gteq",
    "assert_axis_dimension_lt",
    "assert_axis_dimension_lteq",
    "assert_equal",
    "assert_equal_rank",
    "assert_equal_shape",
    "assert_equal_shape_prefix",
    "assert_equal_shape_suffix",
    "assert_equal_size",
    "assert_exactly_one_is_none",
    "assert_is_broadcastable",
    "assert_is_divisible",
    "assert_not_both_none",
    "assert_rank",
    "assert_shape",
    "assert_size",
    "assert_type",
]
