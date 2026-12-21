"""Validated NewType domain identifiers and total smart constructors for zero-chex."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NewType

from ml_switcheroo_types import (
    CanonicalAxisIndex,
    DeviceType,
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    MeshAxisName,
    NodeId,
    NonBoolInt,
    NonEmpty,
    NonNegativeFloat,
    NonNegativeInt,
    Ok,
    OpName,
    PositiveInt,
    Result,
    SeedU32,
    SsaValueName,
    UnitIntervalFloat,
    Valid,
    ValidatedShape,
    Validation,
    is_non_bool_int,
    parse_canonical_axis,
    parse_device_spec,
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
    parse_seed_u32,
    parse_unit_interval_float,
    validate_concrete_shape,
)

from zero_chex._algebra.errors import (
    AxisDimensionDomainFault,
    DevicePlacementDomainFault,
    IrUpstreamDomainFault,
    NumericalGradDomainFault,
    ShapeRankDomainFault,
    ZeroChexDomainError,
)

DimensionSymbol = NewType("DimensionSymbol", str)
PlatformName = NewType("PlatformName", str)
PositiveDeviceCount = NewType("PositiveDeviceCount", int)
PositiveDiffOrder = NewType("PositiveDiffOrder", int)

SUPPORTED_PLATFORMS: frozenset[str] = frozenset(
    {
        DeviceType.CPU.value,
        DeviceType.GPU.value,
        DeviceType.TPU.value,
    }
)


def validate_axis_index(
    axis: int,
    ndim: int,
) -> Result[ZeroChexDomainError, CanonicalAxisIndex]:
    """Validate and canonicalize a signed axis index into ``[0, ndim)`` via Tier-0 ``parse_canonical_axis``.

    Args:
        axis: Candidate signed integer axis index.
        ndim: Non-negative tensor rank.

    Returns:
        ``Ok(CanonicalAxisIndex)`` when in-bounds, or ``Err(AxisDimensionDomainFault)``.
    """
    parsed = parse_canonical_axis(axis, ndim)
    if isinstance(parsed, Err):
        return Err(
            AxisDimensionDomainFault(
                axis=int(axis),
                ndim=int(ndim),
                actual_dim=None,
                expected_desc="",
            )
        )
    return Ok(parsed.value)


def validate_shape_dims(
    dims: Sequence[int],
    operation: str = "shape",
) -> Validation[NonEmpty[ZeroChexDomainError], ValidatedShape]:
    """Applicatively validate ``dims`` via Tier-0 ``validate_concrete_shape``, accumulating ``ZeroChexDomainError``s.

    Args:
        dims: Candidate sequence of integer tensor dimensions.
        operation: Operation label for diagnostic reporting.

    Returns:
        ``Valid(ValidatedShape)`` when all dimensions are non-boolean non-negative ints, else ``Invalid``.
    """
    validated = validate_concrete_shape(dims)
    if isinstance(validated, Valid):
        return Valid(validated.value)
    raw_tuple = tuple(int(d) for d in dims)
    faults: list[ZeroChexDomainError] = [
        ShapeRankDomainFault(
            actual_shape=raw_tuple,
            expected_pattern="tuple[NonNegativeInt, ...]",
            operation=f"{operation}: {err.reason}",
        )
        for err in validated.errors
    ]
    return Invalid(NonEmpty(head=faults[0], tail=tuple(faults[1:])))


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
    """Validate a compute platform or backend name via Tier-0 ``parse_device_spec`` into ``PlatformName``.

    Args:
        raw: Candidate platform identifier (e.g. ``"cpu"``, ``"gpu"``, ``"tpu"``).
        label: Diagnostic label (``"device type"`` or ``"backend"``) used in error formatting.

    Returns:
        ``Ok(PlatformName)`` on supported Chex platforms, else ``Err(DevicePlacementDomainFault)``.
    """
    parsed = parse_device_spec(raw)
    if isinstance(parsed, Ok) and parsed.value.device_type.value in SUPPORTED_PLATFORMS:
        return Ok(PlatformName(parsed.value.device_type.value))
    return Err(
        DevicePlacementDomainFault(
            detail=f"Unknown {label}: {raw}",
            is_unknown_platform=True,
        )
    )


def validate_positive_device_count(n: int) -> Result[ZeroChexDomainError, PositiveDeviceCount]:
    """Validate a strictly positive simulated host CPU device count via Tier-0 ``parse_positive_int``.

    Args:
        n: Candidate simulated CPU device count.

    Returns:
        ``Ok(PositiveDeviceCount)`` if ``n >= 1`` and non-boolean, else ``Err(DevicePlacementDomainFault)``.
    """
    parsed = parse_positive_int(n)
    if isinstance(parsed, Err):
        return Err(
            DevicePlacementDomainFault(
                detail=f"Number of CPU devices must be >= 1, got {n}.",
                is_unknown_platform=True,
            )
        )
    return Ok(PositiveDeviceCount(int(parsed.value)))


def validate_diff_order(order: int) -> Result[ZeroChexDomainError, PositiveDiffOrder]:
    """Validate a strictly positive numerical differentiation order via Tier-0 ``parse_positive_int``.

    Args:
        order: Candidate differentiation order.

    Returns:
        ``Ok(PositiveDiffOrder)`` if ``order >= 1`` and non-boolean, else ``Err(NumericalGradDomainFault)``.
    """
    parsed = parse_positive_int(order)
    if isinstance(parsed, Err):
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
    return Ok(PositiveDiffOrder(int(parsed.value)))


__all__ = [
    "CanonicalAxisIndex",
    "DimensionSymbol",
    "MeshAxisName",
    "NodeId",
    "NonBoolInt",
    "NonNegativeFloat",
    "NonNegativeInt",
    "OpName",
    "PlatformName",
    "PositiveDeviceCount",
    "PositiveDiffOrder",
    "PositiveInt",
    "SUPPORTED_PLATFORMS",
    "SeedU32",
    "SsaValueName",
    "UnitIntervalFloat",
    "ValidatedShape",
    "is_non_bool_int",
    "parse_canonical_axis",
    "parse_dimension_symbol",
    "parse_non_negative_float",
    "parse_non_negative_int",
    "parse_platform_name",
    "parse_positive_int",
    "parse_seed_u32",
    "parse_unit_interval_float",
    "validate_axis_index",
    "validate_concrete_shape",
    "validate_diff_order",
    "validate_positive_device_count",
    "validate_shape_dims",
]
