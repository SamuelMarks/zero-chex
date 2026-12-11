"""Scalar value assertions for zero_chex."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ml_switcheroo_ir import Err, Ok, Result

from zero_chex._algebra.errors import (
    ScalarDomainFault,
    ZeroChexDomainError,
    raise_chex_boundary,
    raise_chex_domain_error,
)
from zero_chex._src.asserts_internal import (
    are_asserts_enabled,
)
from zero_chex._src.asserts_internal import (
    extract_flat_scalars as _extract_flat_scalars,
)
from zero_chex.types import (
    ArrayProtocol,
    Numeric,
    PyTree,
    Scalar,
    VariableLeafProtocol,
)


def _extract_scalar_result(x: PyTree) -> Result[ZeroChexDomainError, Scalar]:
    """Purely validate that ``x`` is a numeric scalar or 0-D array and return ``Result``.

    Args:
        x: Value to validate and extract.

    Returns:
        ``Ok(Scalar)`` when ``x`` is a scalar or 0-D array, else ``Err(ScalarDomainFault)``.
    """
    if isinstance(x, VariableLeafProtocol):
        return _extract_scalar_result(x.value)
    if isinstance(x, (int, float, complex, bool)):
        return Ok(x)
    if isinstance(x, ArrayProtocol) and x.shape == ():
        items = _extract_flat_scalars(x)
        if items:
            return Ok(items[0])
        return Err(
            ScalarDomainFault(
                actual_repr=repr(x),
                constraint=f"The argument {x!r} is an empty 0-D array with no scalar value.",
            )
        )
    return Err(
        ScalarDomainFault(
            actual_repr=repr(x),
            constraint=f"The argument {x!r} must be a scalar, got {type(x).__name__}.",
        )
    )


def _extract_real_scalar_result(x: PyTree) -> Result[ZeroChexDomainError, float]:
    """Purely validate that ``x`` is an ordered real numeric scalar and return ``Result``.

    Args:
        x: Value to validate and convert.

    Returns:
        ``Ok(float)`` when ``x`` is a real scalar, else ``Err(ScalarDomainFault)``.
    """
    raw_res = _extract_scalar_result(x)
    if isinstance(raw_res, Err):
        return raw_res
    raw = raw_res.value
    if isinstance(raw, complex):
        return Err(
            ScalarDomainFault(
                actual_repr=repr(x),
                constraint=f"The argument {x!r} must be a real scalar for ordering comparisons, got complex {raw!r}.",
            )
        )
    return Ok(float(raw))


def assert_scalar(
    x: Numeric | PyTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that x is a Python scalar (int, float, complex, bool) or 0-D array.

    Args:
        x: The value to check.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If assertions are enabled and x is not a scalar.
    """
    if not are_asserts_enabled():
        return
    raise_chex_boundary(
        _extract_scalar_result(x),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )


def assert_scalar_in(
    x: Numeric | PyTree,
    min_: float | int,
    max_: float | int,
    included: bool = True,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that scalar x lies within the interval bounded by min_ and max_.

    Args:
        x: The scalar value to check.
        min_: Lower bound of the interval.
        max_: Upper bound of the interval.
        included: If True, checks closed interval [min_, max_]; otherwise open (min_, max_).
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If x is not a real scalar, is NaN, or falls outside the specified interval.
    """
    if not are_asserts_enabled():
        return
    val = raise_chex_boundary(
        _extract_real_scalar_result(x),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )
    if included:
        if math.isnan(val) or not (min_ <= val <= max_):
            raise_chex_domain_error(
                ScalarDomainFault(
                    actual_repr=repr(val),
                    constraint=f"The argument x must be in [{min_}, {max_}], was {val}.",
                ),
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
    elif math.isnan(val) or not (min_ < val < max_):
        raise_chex_domain_error(
            ScalarDomainFault(
                actual_repr=repr(val),
                constraint=f"The argument x must be in ({min_}, {max_}), was {val}.",
            ),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_scalar_negative(
    x: Numeric | PyTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that scalar x is strictly negative (x < 0).

    Args:
        x: The scalar value to check.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If x is not a real scalar, is NaN, or x >= 0.
    """
    if not are_asserts_enabled():
        return
    val = raise_chex_boundary(
        _extract_real_scalar_result(x),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )
    if math.isnan(val) or not (val < 0):
        raise_chex_domain_error(
            ScalarDomainFault(
                actual_repr=repr(val),
                constraint=f"The argument x must be negative, was {val}.",
            ),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_scalar_non_negative(
    x: Numeric | PyTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that scalar x is non-negative (x >= 0).

    Args:
        x: The scalar value to check.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If x is not a real scalar, is NaN, or x < 0.
    """
    if not are_asserts_enabled():
        return
    val = raise_chex_boundary(
        _extract_real_scalar_result(x),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )
    if math.isnan(val) or not (val >= 0):
        raise_chex_domain_error(
            ScalarDomainFault(
                actual_repr=repr(val),
                constraint=f"The argument x must be non-negative, was {val}.",
            ),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_scalar_positive(
    x: Numeric | PyTree,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that scalar x is strictly positive (x > 0).

    Args:
        x: The scalar value to check.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If x is not a real scalar, is NaN, or x <= 0.
    """
    if not are_asserts_enabled():
        return
    val = raise_chex_boundary(
        _extract_real_scalar_result(x),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )
    if math.isnan(val) or not (val > 0):
        raise_chex_domain_error(
            ScalarDomainFault(
                actual_repr=repr(val),
                constraint=f"The argument x must be positive, was {val}.",
            ),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


__all__ = [
    "assert_scalar",
    "assert_scalar_in",
    "assert_scalar_negative",
    "assert_scalar_non_negative",
    "assert_scalar_positive",
]
