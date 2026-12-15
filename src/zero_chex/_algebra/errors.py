"""Closed algebraic ZeroChexDomainError sum type, catamorphisms, and Chex boundary projection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NoReturn, TypeAlias, TypeVar

from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    format_compiler_domain_error,
)
from ml_switcheroo_ir import (
    DimensionType,
    Eq,
    Err,
    Invalid,
    IrDomainError,
    NonEmpty,
    Pretty,
    Result,
    Validation,
    format_ir_domain_error,
)

_R = TypeVar("_R")
_T = TypeVar("_T")

FormatVar: TypeAlias = int | float | complex | bool | str
ErrorShapeDim: TypeAlias = DimensionType


@dataclass(frozen=True, slots=True)
class IrUpstreamDomainFault:
    """Upstream ``ml-switcheroo-ir`` domain failure embedded into ``ZeroChexDomainError``.

    Attributes:
        error: Closed ``IrDomainError`` variant from ``ml-switcheroo-ir``.
    """

    error: IrDomainError


@dataclass(frozen=True, slots=True)
class CompilerUpstreamDomainFault:
    """Upstream ``ml-switcheroo-compiler`` domain failure embedded into ``ZeroChexDomainError``.

    Attributes:
        error: Closed ``CompilerDomainError`` variant from ``ml-switcheroo-compiler``.
    """

    error: CompilerDomainError


@dataclass(frozen=True, slots=True)
class ScalarDomainFault:
    """Scalar extraction, type, or interval constraint failure variant of ``ZeroChexDomainError``.

    Attributes:
        actual_repr: Formatted representation of the offending value.
        constraint: Human-readable scalar invariant description.
    """

    actual_repr: str
    constraint: str


@dataclass(frozen=True, slots=True)
class ShapeRankDomainFault:
    """Tensor shape, rank, size, broadcast, or divisibility mismatch variant of ``ZeroChexDomainError``.

    Attributes:
        actual_shape: Observed tensor shape tuple (or empty tuple when rank/size-independent).
        expected_pattern: Expected shape/rank/size description.
        operation: Diagnostic message describing the failed shape/rank invariant.
    """

    actual_shape: tuple[ErrorShapeDim, ...]
    expected_pattern: str
    operation: str


@dataclass(frozen=True, slots=True)
class AxisDimensionDomainFault:
    """Out-of-bounds axis index or failed axis dimension comparator variant of ``ZeroChexDomainError``.

    Attributes:
        axis: Requested signed axis index.
        ndim: Tensor rank against which ``axis`` was checked.
        actual_dim: Observed dimension size when ``axis`` is in-bounds, or ``None`` when out-of-bounds.
        expected_desc: Optional expected dimension comparator description.
    """

    axis: int
    ndim: int
    actual_dim: ErrorShapeDim | None
    expected_desc: str


@dataclass(frozen=True, slots=True)
class DTypeMismatchDomainFault:
    """Element data-type mismatch or missing dtype attribute variant of ``ZeroChexDomainError``.

    Attributes:
        actual_dtype: Observed dtype or value representation.
        expected_dtype: Expected dtype specification representation.
        path: PyTree path or context label (e.g. ``"root"``).
    """

    actual_dtype: str
    expected_dtype: str
    path: str


@dataclass(frozen=True, slots=True)
class PyTreeStructureDomainFault:
    """PyTree container hierarchy or arity mismatch variant of ``ZeroChexDomainError``.

    Attributes:
        expected_treedef: Expected ``PyTreeDef`` representation.
        actual_treedef: Observed ``PyTreeDef`` representation.
        context: Operation name where structural equivalence failed.
    """

    expected_treedef: str
    actual_treedef: str
    context: str


@dataclass(frozen=True, slots=True)
class PyTreeLeafDomainFault:
    """PyTree leaf predicate failure (NaN, Inf, None, equality, closeness, ULP) variant.

    Attributes:
        path: Slash-delimited PyTree key path (or ``"root"``).
        detail: Human-readable leaf failure diagnostic.
    """

    path: str
    detail: str


@dataclass(frozen=True, slots=True)
class DevicePlacementDomainFault:
    """Device count, backend restriction, host residence, or sharding failure variant.

    Attributes:
        detail: Human-readable device or sharding failure diagnostic.
        is_unknown_platform: Whether this fault stems from an unrecognized platform/backend name.
    """

    detail: str
    is_unknown_platform: bool = False


@dataclass(frozen=True, slots=True)
class NumericalGradDomainFault:
    """Analytical versus finite-difference gradient mismatch variant of ``ZeroChexDomainError``.

    Attributes:
        arg_index: Zero-based positional argument index.
        elem_index: Zero-based flattened element index within the argument.
        analytical: Evaluated analytical derivative value.
        numerical: Evaluated finite-difference derivative value.
        atol: Configured absolute tolerance.
        detail: Explicit diagnostic message when non-finite or tolerance-invalid.
    """

    arg_index: int
    elem_index: int
    analytical: float
    numerical: float
    atol: float
    detail: str = ""


@dataclass(frozen=True, slots=True)
class TraceCountDomainFault:
    """Excessive JIT/PMAP trace count failure variant of ``ZeroChexDomainError``.

    Attributes:
        max_traces: Maximum permitted trace count ``n``.
        actual_traces: Observed trace count exceeding ``max_traces``.
    """

    max_traces: int
    actual_traces: int


@dataclass(frozen=True, slots=True)
class ChexifyBatchDomainFault:
    """Functionalized ``chexify`` runtime check failure variant of ``ZeroChexDomainError``.

    Attributes:
        categories: Active ``ChexifyChecks`` category names.
        messages: Non-empty collection of recorded ``chexify`` failure messages.
    """

    categories: frozenset[str]
    messages: NonEmpty[str]


@dataclass(frozen=True, slots=True)
class BatchZeroChexFault:
    """Non-empty applicative batch of ``ZeroChexDomainError`` faults lifted into ``Result``.

    Attributes:
        errors: Non-empty batch of constituent ``ZeroChexDomainError`` values.
    """

    errors: NonEmpty[ZeroChexDomainError]


ZeroChexDomainError: TypeAlias = (
    IrUpstreamDomainFault
    | CompilerUpstreamDomainFault
    | ScalarDomainFault
    | ShapeRankDomainFault
    | AxisDimensionDomainFault
    | DTypeMismatchDomainFault
    | PyTreeStructureDomainFault
    | PyTreeLeafDomainFault
    | DevicePlacementDomainFault
    | NumericalGradDomainFault
    | TraceCountDomainFault
    | ChexifyBatchDomainFault
    | BatchZeroChexFault
)


def fold_zero_chex_error(
    err: ZeroChexDomainError,
    *,
    on_ir: Callable[[IrUpstreamDomainFault], _R],
    on_compiler: Callable[[CompilerUpstreamDomainFault], _R],
    on_scalar: Callable[[ScalarDomainFault], _R],
    on_shape_rank: Callable[[ShapeRankDomainFault], _R],
    on_axis: Callable[[AxisDimensionDomainFault], _R],
    on_dtype: Callable[[DTypeMismatchDomainFault], _R],
    on_pytree_struct: Callable[[PyTreeStructureDomainFault], _R],
    on_pytree_leaf: Callable[[PyTreeLeafDomainFault], _R],
    on_device: Callable[[DevicePlacementDomainFault], _R],
    on_grad: Callable[[NumericalGradDomainFault], _R],
    on_trace: Callable[[TraceCountDomainFault], _R],
    on_chexify: Callable[[ChexifyBatchDomainFault], _R],
    on_batch: Callable[[BatchZeroChexFault], _R],
) -> _R:
    """Exhaustively fold a closed ``ZeroChexDomainError`` value into ``_R``.

    Static union exhaustiveness is verified by narrowing the first twelve variants and
    passing the remaining statically narrowed ``BatchZeroChexFault`` directly to ``on_batch``.

    Args:
        err: Closed ``ZeroChexDomainError`` value to fold.
        on_ir: Handler for ``IrUpstreamDomainFault``.
        on_compiler: Handler for ``CompilerUpstreamDomainFault``.
        on_scalar: Handler for ``ScalarDomainFault``.
        on_shape_rank: Handler for ``ShapeRankDomainFault``.
        on_axis: Handler for ``AxisDimensionDomainFault``.
        on_dtype: Handler for ``DTypeMismatchDomainFault``.
        on_pytree_struct: Handler for ``PyTreeStructureDomainFault``.
        on_pytree_leaf: Handler for ``PyTreeLeafDomainFault``.
        on_device: Handler for ``DevicePlacementDomainFault``.
        on_grad: Handler for ``NumericalGradDomainFault``.
        on_trace: Handler for ``TraceCountDomainFault``.
        on_chexify: Handler for ``ChexifyBatchDomainFault``.
        on_batch: Handler for ``BatchZeroChexFault``.

    Returns:
        Result produced by the matching variant eliminator.
    """
    if isinstance(err, IrUpstreamDomainFault):
        return on_ir(err)
    if isinstance(err, CompilerUpstreamDomainFault):
        return on_compiler(err)
    if isinstance(err, ScalarDomainFault):
        return on_scalar(err)
    if isinstance(err, ShapeRankDomainFault):
        return on_shape_rank(err)
    if isinstance(err, AxisDimensionDomainFault):
        return on_axis(err)
    if isinstance(err, DTypeMismatchDomainFault):
        return on_dtype(err)
    if isinstance(err, PyTreeStructureDomainFault):
        return on_pytree_struct(err)
    if isinstance(err, PyTreeLeafDomainFault):
        return on_pytree_leaf(err)
    if isinstance(err, DevicePlacementDomainFault):
        return on_device(err)
    if isinstance(err, NumericalGradDomainFault):
        return on_grad(err)
    if isinstance(err, TraceCountDomainFault):
        return on_trace(err)
    if isinstance(err, ChexifyBatchDomainFault):
        return on_chexify(err)
    return on_batch(err)


def _format_axis_fault(fault: AxisDimensionDomainFault) -> str:
    """Format an ``AxisDimensionDomainFault`` into a canonical Chex diagnostic message.

    Args:
        fault: Axis dimension domain fault variant.

    Returns:
        Canonical Chex axis error string.
    """
    if fault.actual_dim is None:
        return f"Axis {fault.axis} out of bounds for tensor of rank {fault.ndim}."
    detail = f" ({fault.expected_desc})" if fault.expected_desc else ""
    return f"Expected tensor to have dimension{detail} on axis {fault.axis} but got {fault.actual_dim}."


def _format_grad_fault(fault: NumericalGradDomainFault) -> str:
    """Format a ``NumericalGradDomainFault`` into a canonical Chex diagnostic message.

    Args:
        fault: Numerical gradient domain fault variant.

    Returns:
        Canonical Chex numerical gradient error string.
    """
    if fault.detail:
        return fault.detail
    return (
        f"Gradient mismatch at arg {fault.arg_index}[{fault.elem_index}]: "
        f"analytical={fault.analytical}, numerical={fault.numerical}, atol={fault.atol}."
    )


def format_zero_chex_error(err: ZeroChexDomainError) -> str:
    """Render any ``ZeroChexDomainError`` variant into a deterministic human-readable diagnostic.

    Args:
        err: Closed algebraic error value.

    Returns:
        Formatted diagnostic string.
    """
    return fold_zero_chex_error(
        err,
        on_ir=lambda f: f"IrUpstreamDomainFault({format_ir_domain_error(f.error)})",
        on_compiler=lambda f: f"CompilerUpstreamDomainFault({format_compiler_domain_error(f.error)})",
        on_scalar=lambda f: f.constraint,
        on_shape_rank=lambda f: f.operation,
        on_axis=_format_axis_fault,
        on_dtype=lambda f: (
            f"Leaf dtypes do not match at {f.path}: {f.actual_dtype} != {f.expected_dtype}."
            if f.path != "root"
            else f"Expected type {f.expected_dtype}, got {f.actual_dtype}."
        ),
        on_pytree_struct=lambda f: f"Trees have different structures: {f.expected_treedef} vs {f.actual_treedef}.",
        on_pytree_leaf=lambda f: f.detail if f.path == "root" else f"Error at {f.path}: {f.detail}",
        on_device=lambda f: f.detail,
        on_grad=_format_grad_fault,
        on_trace=lambda f: f"Function is traced > {f.max_traces} times! (actual: {f.actual_traces})",
        on_chexify=lambda f: "; ".join(f.messages.to_tuple()),
        on_batch=lambda f: " | ".join(format_zero_chex_error(sub) for sub in f.errors.to_tuple()),
    )


def format_chex_boundary_message(
    default_msg: str,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[FormatVar] = (),
    include_default_message: bool = True,
) -> str:
    """Compose a Chex boundary error message with optional user formatting.

    Args:
        default_msg: Primary diagnostic string produced by the assertion.
        custom_message: Optional user-supplied message or format template.
        custom_message_format_vars: Positional arguments interpolated into ``custom_message``.
        include_default_message: Whether to include ``default_msg`` alongside ``custom_message``.

    Returns:
        Final formatted Chex boundary error message.
    """
    if custom_message is None:
        return default_msg
    formatted_custom = (
        custom_message.format(*custom_message_format_vars) if custom_message_format_vars else custom_message
    )
    if include_default_message:
        return f"{default_msg} [{formatted_custom}]"
    return f"[Chex] Assertion failed: {formatted_custom}"


def to_chex_exception(
    err: ZeroChexDomainError,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[FormatVar] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> Exception:
    """Project a pure ``ZeroChexDomainError`` onto an upstream-compatible Python exception.

    Args:
        err: Closed algebraic domain error value.
        custom_message: Optional user-supplied message or format template.
        custom_message_format_vars: Positional arguments interpolated into ``custom_message``.
        include_default_message: Whether to retain the default diagnostic message.
        exception_type: Target exception class for assertion failures (defaults to ``AssertionError``).

    Returns:
        Instantiated boundary ``Exception`` ready to be raised at an imperative API edge.
    """
    if isinstance(err, BatchZeroChexFault):
        return to_chex_exception(
            err.errors.head,
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    if isinstance(err, DevicePlacementDomainFault) and err.is_unknown_platform:
        return ValueError(err.detail)
    default_msg = format_zero_chex_error(err)
    final_msg = format_chex_boundary_message(
        default_msg,
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
    )
    return exception_type(final_msg)


def raise_chex_domain_error(
    err: ZeroChexDomainError,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[FormatVar] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> NoReturn:
    """Project ``err`` to a Python exception and raise it unconditionally.

    Args:
        err: Closed algebraic domain error value.
        custom_message: Optional user-supplied message or format template.
        custom_message_format_vars: Positional arguments interpolated into ``custom_message``.
        include_default_message: Whether to retain the default diagnostic message.
        exception_type: Target exception class for assertion failures.

    Raises:
        Exception: Projected boundary exception.
    """
    raise to_chex_exception(
        err,
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )


def raise_chex_boundary(
    res: Result[ZeroChexDomainError, _T],
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[FormatVar] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> _T:
    """Unwrap an ``Ok`` result or raise the projected Chex boundary exception on ``Err``.

    Args:
        res: Pure ``Result[ZeroChexDomainError, _T]`` computation outcome.
        custom_message: Optional user-supplied message or format template.
        custom_message_format_vars: Positional arguments interpolated into ``custom_message``.
        include_default_message: Whether to retain the default diagnostic message.
        exception_type: Target exception class for assertion failures.

    Returns:
        Unwrapped ``Ok`` payload.

    Raises:
        Exception: Upstream-compatible Chex exception projected from ``res.error``.
    """
    if isinstance(res, Err):
        raise_chex_domain_error(
            res.error,
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    return res.value


def raise_chex_validation_boundary(
    val: Validation[NonEmpty[ZeroChexDomainError], _T],
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[FormatVar] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> _T:
    """Unwrap a ``Valid`` outcome or raise the projected Chex boundary exception on ``Invalid``.

    Args:
        val: Pure ``Validation[NonEmpty[ZeroChexDomainError], _T]`` computation outcome.
        custom_message: Optional user-supplied message or format template.
        custom_message_format_vars: Positional arguments interpolated into ``custom_message``.
        include_default_message: Whether to retain the default diagnostic message.
        exception_type: Target exception class for assertion failures.

    Returns:
        Unwrapped ``Valid`` payload.

    Raises:
        Exception: Upstream-compatible Chex exception projected from ``val.errors``.
    """
    if isinstance(val, Invalid):
        raise_chex_domain_error(
            BatchZeroChexFault(errors=val.errors),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )
    return val.value


ZERO_CHEX_ERROR_EQ: Eq[ZeroChexDomainError] = Eq(eq=lambda lhs, rhs: lhs == rhs)
ZERO_CHEX_ERROR_PRETTY: Pretty[ZeroChexDomainError] = Pretty(render=format_zero_chex_error)

__all__ = [
    "AxisDimensionDomainFault",
    "BatchZeroChexFault",
    "ChexifyBatchDomainFault",
    "CompilerUpstreamDomainFault",
    "DTypeMismatchDomainFault",
    "DevicePlacementDomainFault",
    "FormatVar",
    "IrUpstreamDomainFault",
    "NumericalGradDomainFault",
    "PyTreeLeafDomainFault",
    "PyTreeStructureDomainFault",
    "ScalarDomainFault",
    "ShapeRankDomainFault",
    "TraceCountDomainFault",
    "ZERO_CHEX_ERROR_EQ",
    "ZERO_CHEX_ERROR_PRETTY",
    "ZeroChexDomainError",
    "fold_zero_chex_error",
    "format_chex_boundary_message",
    "format_zero_chex_error",
    "raise_chex_boundary",
    "raise_chex_domain_error",
    "raise_chex_validation_boundary",
    "to_chex_exception",
]
