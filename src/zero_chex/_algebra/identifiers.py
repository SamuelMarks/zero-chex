"""Validated NewType domain identifiers and total smart constructors for zero-chex."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_ir import (
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    MeshAxisName,
    NodeId,
    NonEmpty,
    Ok,
    OpName,
    Result,
    SsaValueName,
    Valid,
    Validation,
    is_non_bool_int,
)

from zero_chex._algebra.errors import (
    AxisDimensionDomainFault,
    DevicePlacementDomainFault,
    IrUpstreamDomainFault,
    NumericalGradDomainFault,
    ShapeRankDomainFault,
    ZeroChexDomainError,
)

CanonicalAxisIndex = NewType("CanonicalAxisIndex", int)
ValidatedShape = NewType("ValidatedShape", tuple[int, ...])
DimensionSymbol = NewType("DimensionSymbol", str)
PlatformName = NewType("PlatformName", str)
PositiveDeviceCount = NewType("PositiveDeviceCount", int)
PositiveDiffOrder = NewType("PositiveDiffOrder", int)

SUPPORTED_PLATFORMS: frozenset[str] = frozenset({"cpu", "gpu", "tpu"})


def validate_axis_index(
    axis: int,
    ndim: int,
) -> Result[ZeroChexDomainError, CanonicalAxisIndex]:
    """Validate and canonicalize a signed axis index into ``[0, ndim)`` rejecting booleans.

    Args:
        axis: Candidate signed integer axis index.
        ndim: Non-negative tensor rank.

    Returns:
        ``Ok(CanonicalAxisIndex)`` when in-bounds, or ``Err(AxisDimensionDomainFault)``.
    """
    if not is_non_bool_int(axis) or not is_non_bool_int(ndim) or ndim <= 0:
        return Err(
            AxisDimensionDomainFault(
                axis=int(axis),
                ndim=int(ndim),
                actual_dim=None,
                expected_desc="",
            )
        )
    normalized = axis if axis >= 0 else ndim + axis
    if normalized < 0 or normalized >= ndim:
        return Err(
            AxisDimensionDomainFault(
                axis=axis,
                ndim=ndim,
                actual_dim=None,
                expected_desc="",
            )
        )
    return Ok(CanonicalAxisIndex(normalized))


def validate_shape_dims(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroChexDomainError], ValidatedShape]:
    """Applicatively validate every dimension in ``dims``, accumulating all errors into ``NonEmpty``.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation label for diagnostic reporting.

    Returns:
        ``Valid(ValidatedShape)`` when all dimensions are non-boolean non-negative ints, else ``Invalid``.
    """
    faults: list[ZeroChexDomainError] = []
    cleaned: list[int] = []
    raw_tuple = tuple(int(d) for d in dims)
    for idx, dim in enumerate(dims):
        if not is_non_bool_int(dim):
            faults.append(
                ShapeRankDomainFault(
                    actual_shape=raw_tuple,
                    expected_pattern="tuple[NonNegativeInt, ...]",
                    operation=f"{operation}: dimension[{idx}] must be a non-boolean int, got {dim!r}",
                )
            )
        elif dim < 0:
            faults.append(
                ShapeRankDomainFault(
                    actual_shape=raw_tuple,
                    expected_pattern="tuple[NonNegativeInt, ...]",
                    operation=f"{operation}: dimension[{idx}] must be >= 0, got {dim}",
                )
            )
        else:
            cleaned.append(dim)
    if faults:
        return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    return Valid(ValidatedShape(tuple(cleaned)))


def parse_dimension_symbol(raw: str) -> Result[ZeroChexDomainError, DimensionSymbol]:
    """Validate a single-character ASCII symbolic dimension identifier for ``chex.Dimensions``.

    Args:
        raw: Candidate dimension symbol string.

    Returns:
        ``Ok(DimensionSymbol)`` when ``raw`` is a single ASCII letter, else ``Err(IrUpstreamDomainFault)``.
    """
    if len(raw) != 1 or not raw.isalpha() or not raw.isascii():
        return Err(
            IrUpstreamDomainFault(
                IdentifierParseError(
                    kind=IdentifierKind.SSA_VALUE_NAME,
                    raw_value=raw,
                    reason=f"Dimension symbol must be a single ASCII letter, got {raw!r}.",
                )
            )
        )
    return Ok(DimensionSymbol(raw))


def parse_platform_name(
    raw: str,
    *,
    label: str = "device type",
) -> Result[ZeroChexDomainError, PlatformName]:
    """Validate a compute platform or backend name into a canonical lowercase ``PlatformName``.

    Args:
        raw: Candidate platform identifier (e.g. ``"cpu"``, ``"gpu"``, ``"tpu"``).
        label: Diagnostic label (``"device type"`` or ``"backend"``) used in error formatting.

    Returns:
        ``Ok(PlatformName)`` on supported platforms, else ``Err(DevicePlacementDomainFault)``.
    """
    normalized = raw.strip().lower()
    if normalized not in SUPPORTED_PLATFORMS:
        return Err(
            DevicePlacementDomainFault(
                detail=f"Unknown {label}: {raw}",
                is_unknown_platform=True,
            )
        )
    return Ok(PlatformName(normalized))


def validate_positive_device_count(n: int) -> Result[ZeroChexDomainError, PositiveDeviceCount]:
    """Validate a strictly positive simulated host CPU device count rejecting booleans.

    Args:
        n: Candidate simulated CPU device count.

    Returns:
        ``Ok(PositiveDeviceCount)`` if ``n >= 1`` and non-boolean, else ``Err(DevicePlacementDomainFault)``.
    """
    if not is_non_bool_int(n) or n < 1:
        return Err(
            DevicePlacementDomainFault(
                detail=f"Number of CPU devices must be >= 1, got {n}.",
                is_unknown_platform=True,
            )
        )
    return Ok(PositiveDeviceCount(n))


def validate_diff_order(order: int) -> Result[ZeroChexDomainError, PositiveDiffOrder]:
    """Validate a strictly positive numerical differentiation order rejecting booleans.

    Args:
        order: Candidate differentiation order.

    Returns:
        ``Ok(PositiveDiffOrder)`` if ``order >= 1`` and non-boolean, else ``Err(NumericalGradDomainFault)``.
    """
    if not is_non_bool_int(order) or order < 1:
        return Err(
            NumericalGradDomainFault(
                arg_index=0,
                elem_index=0,
                analytical=0.0,
                numerical=0.0,
                atol=0.0,
                detail="Differentiation order must be at least 1.",
            )
        )
    return Ok(PositiveDiffOrder(order))


__all__ = [
    "CanonicalAxisIndex",
    "DimensionSymbol",
    "MeshAxisName",
    "NodeId",
    "OpName",
    "PlatformName",
    "PositiveDeviceCount",
    "PositiveDiffOrder",
    "SUPPORTED_PLATFORMS",
    "SsaValueName",
    "ValidatedShape",
    "parse_dimension_symbol",
    "parse_platform_name",
    "validate_axis_index",
    "validate_diff_order",
    "validate_positive_device_count",
    "validate_shape_dims",
]
