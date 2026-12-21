"""Device availability, placement, host residence, and sharding assertions for zero_chex."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_types import Ok
from ml_switcheroo_types.device import (
    DEVICE_EQ as TIER0_DEVICE_EQ,
)
from ml_switcheroo_types.device import (
    Device as Tier0Device,
)
from ml_switcheroo_types.device import (
    DeviceType,
    parse_device_spec,
)
from zero_jax._types import PyTreeLeaf as JaxPyTreeLeaf

from zero_chex._algebra.errors import (
    DevicePlacementDomainFault,
    raise_chex_boundary,
    raise_chex_domain_error,
)
from zero_chex._src.asserts_internal import (
    are_asserts_enabled,
)
from zero_chex._src.asserts_internal import (
    check_backend_permitted_result as _check_backend_permitted_result,
)
from zero_chex._src.asserts_internal import (
    num_devices_available as _num_devices_available,
)
from zero_chex._src.asserts_internal import (
    raise_chex_error as _raise_chex_error,
)
from zero_chex._src.tree_util import tree_leaves
from zero_chex.types import (
    CompilerTensor,
    Device,
    DeviceProtocol,
    DevicesMethodProtocol,
    JaxNdarray,
    LeafValue,
    MetadataVariableLeafProtocol,
    NamedSharding,
    NestedToListArrayProtocol,
    PartitionSpec,
    PyTree,
    Scalar,
    ShardingAttrProtocol,
    ShardingProtocol,
    SingleDeviceSharding,
    VariableLeafProtocol,
)


def _coerce_device_item(
    item: DeviceProtocol | CompilerDevice | Tier0Device | JaxPyTreeLeaf,
) -> DeviceProtocol:
    """Convert a device object or string identifier into a ``DeviceProtocol`` via Tier-0 ``parse_device_spec``.

    Args:
        item: DeviceProtocol, CompilerDevice, Tier0Device, or string device identifier.

    Returns:
        Normalized DeviceProtocol instance.
    """
    if isinstance(item, CompilerDevice):
        parsed_comp = parse_device_spec(f"{item.type}:{item.index}")
        if isinstance(parsed_comp, Ok) and parsed_comp.value.device_type in (
            DeviceType.CPU,
            DeviceType.GPU,
            DeviceType.CUDA,
            DeviceType.ROCM,
            DeviceType.TPU,
        ):
            return Device.from_tier0_device(parsed_comp.value)
        return Device(item.type.lower(), item.index)
    if isinstance(item, Tier0Device):
        return Device.from_tier0_device(item)
    if isinstance(item, DeviceProtocol):
        return Device(item.platform.lower(), item.id)
    raw = str(item).strip().lower()
    parsed_raw = parse_device_spec(raw)
    if isinstance(parsed_raw, Ok) and parsed_raw.value.device_type in (
        DeviceType.CPU,
        DeviceType.GPU,
        DeviceType.CUDA,
        DeviceType.ROCM,
        DeviceType.TPU,
    ):
        return Device.from_tier0_device(parsed_raw.value)
    if "index=" in raw and "'" in raw:
        return Device(raw.split("'", 2)[1], int(raw.split("index=", 1)[1].split()[0]))
    return Device(DeviceType.CPU.value, 0)


def _devices_match(actual: DeviceProtocol, expected: DeviceProtocol) -> bool:
    """Compare two ``DeviceProtocol`` descriptors delegating to Tier-0 ``DEVICE_EQ`` when representable.

    Args:
        actual: Device descriptor discovered on a PyTree leaf.
        expected: Target device descriptor requested by caller.

    Returns:
        True when both descriptors resolve to equal devices.
    """
    parsed_a = parse_device_spec(f"{actual.platform}:{actual.id}")
    parsed_e = parse_device_spec(f"{expected.platform}:{expected.id}")
    if isinstance(parsed_a, Ok) and isinstance(parsed_e, Ok):
        return actual.platform == expected.platform and TIER0_DEVICE_EQ.eq(parsed_a.value, parsed_e.value)
    return actual == expected


def _extract_sharding_obj(
    leaf: LeafValue,
) -> ShardingProtocol | NamedSharding | PartitionSpec | SingleDeviceSharding | None:
    """Extract the active sharding descriptor from a leaf, Variable metadata, or inner array.

    Args:
        leaf: PyTree leaf to inspect.

    Returns:
        Sharding descriptor or None if unsharded.
    """
    if isinstance(leaf, VariableLeafProtocol):
        if isinstance(leaf, MetadataVariableLeafProtocol) and isinstance(leaf.metadata, Mapping):
            meta_sharding = leaf.metadata.get("sharding")
            if isinstance(meta_sharding, Sequence) and not isinstance(meta_sharding, str) and len(meta_sharding) > 0:
                return PartitionSpec(tuple(str(axis) for axis in meta_sharding))
        inner_val = leaf.value
        if isinstance(
            inner_val,
            (JaxNdarray, ShardingAttrProtocol, VariableLeafProtocol),
        ):
            return _extract_sharding_obj(inner_val)
        return None
    if isinstance(leaf, JaxNdarray):
        raw_s = leaf._sharding
        if isinstance(
            raw_s,
            (NamedSharding, PartitionSpec, SingleDeviceSharding, ShardingProtocol),
        ):
            return raw_s
        return None
    if isinstance(leaf, ShardingAttrProtocol):
        return leaf.sharding
    return None


def _extract_sharding_device_set(leaf: LeafValue) -> frozenset[DeviceProtocol] | None:
    """Extract the frozenset of DeviceProtocol instances from a sharded leaf if available.

    Args:
        leaf: PyTree leaf to inspect.

    Returns:
        Frozenset of DeviceProtocol instances, or None if not device-set based.
    """
    sharding = _extract_sharding_obj(leaf)
    if isinstance(sharding, (NamedSharding, ShardingProtocol)):
        return frozenset(_coerce_device_item(d) for d in sharding.device_set)
    return None


def _extract_leaf_devices(leaf: LeafValue) -> Sequence[DeviceProtocol] | None:
    """Extract the sequence of devices on which a leaf resides.

    Args:
        leaf: PyTree leaf to inspect.

    Returns:
        Sequence of DeviceProtocol instances, or None if leaf is not device-placed.
    """
    if isinstance(leaf, VariableLeafProtocol):
        inner = leaf.value
        if isinstance(
            inner,
            (DevicesMethodProtocol, JaxNdarray, CompilerTensor, NestedToListArrayProtocol, VariableLeafProtocol),
        ):
            return _extract_leaf_devices(inner)
        return None
    if isinstance(leaf, DevicesMethodProtocol):
        return leaf.devices()
    if isinstance(leaf, JaxNdarray):
        sharding = leaf.sharding
        if isinstance(sharding, (SingleDeviceSharding, NamedSharding, ShardingProtocol)):
            return tuple(_coerce_device_item(d) for d in sharding.device_set)
        t_dev = leaf._tensor.device
        return (Device(t_dev.type.lower(), t_dev.index),)
    if isinstance(leaf, CompilerTensor):
        c_dev = leaf.device
        return (Device(c_dev.type.lower(), c_dev.index),)
    if isinstance(leaf, NestedToListArrayProtocol):
        return (Device("cpu", 0),)
    return None


def assert_devices_available(
    n: int,
    devtype: str,
    backend: str | None = None,
    not_less_than: bool = False,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that n devices of devtype are available on the specified backend.

    Args:
        n: Expected number of available devices.
        devtype: Device platform string ('cpu', 'gpu', or 'tpu').
        backend: Optional backend identifier (defaults to devtype).
        not_less_than: If True, asserts available >= n; otherwise available == n.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        ValueError: If devtype or backend is not a recognized platform.
        Exception: If the available device count does not satisfy the condition.
    """
    if not are_asserts_enabled():
        return
    dtype_lower = devtype.lower()
    raise_chex_boundary(
        _check_backend_permitted_result(backend, dtype_lower),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )
    available = _num_devices_available(dtype_lower)
    if not_less_than:
        if available < n:
            raise_chex_domain_error(
                DevicePlacementDomainFault(detail=f"Only {available} < {n} {dtype_lower.upper()}s available."),
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
    elif available != n:
        raise_chex_domain_error(
            DevicePlacementDomainFault(detail=f"No {n} {dtype_lower.upper()}s available (found {available})."),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_gpu_available(
    backend: str | None = None,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that at least one GPU device is available.

    Args:
        backend: Optional backend name to query.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If no GPU devices are available.
    """
    if not are_asserts_enabled():
        return
    raise_chex_boundary(
        _check_backend_permitted_result(backend, "gpu"),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )
    if _num_devices_available("gpu") < 1:
        raise_chex_domain_error(
            DevicePlacementDomainFault(detail="No GPU devices available."),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def assert_tpu_available(
    backend: str | None = None,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that at least one TPU device is available.

    Args:
        backend: Optional backend name to query.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If no TPU devices are available.
    """
    if not are_asserts_enabled():
        return
    raise_chex_boundary(
        _check_backend_permitted_result(backend, "tpu"),
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
        exception_type=exception_type,
    )
    if _num_devices_available("tpu") < 1:
        raise_chex_domain_error(
            DevicePlacementDomainFault(detail="No TPU devices available."),
            custom_message=custom_message,
            custom_message_format_vars=custom_message_format_vars,
            include_default_message=include_default_message,
            exception_type=exception_type,
        )


def _check_sharding(leaf: LeafValue) -> bool:
    """Determine whether a PyTree leaf has an active sharding configuration.

    Args:
        leaf: The PyTree leaf to inspect.

    Returns:
        True if leaf has a non-None NamedSharding, PartitionSpec, or ShardingProtocol.
    """
    sharding = _extract_sharding_obj(leaf)
    if sharding is None or isinstance(sharding, SingleDeviceSharding):
        return False
    if isinstance(sharding, PartitionSpec):
        return len(sharding.axes) > 0 and any(p is not None for p in sharding.axes)
    return len(sharding.device_set) > 0


def assert_tree_is_on_device(
    tree: PyTree,
    platform: Sequence[str] | str = ("gpu", "tpu"),
    device: DeviceProtocol | None = None,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that all leaves of a PyTree reside on the specified platform(s) and/or device.

    Args:
        tree: The PyTree whose leaves are checked.
        platform: Allowed platform string or sequence of platform strings.
        device: Optional specific DeviceProtocol instance required for all leaves.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If any leaf is not on a device or does not match platform/device.
    """
    if not are_asserts_enabled():
        return
    platforms = (platform,) if isinstance(platform, str) else tuple(platform)
    for leaf in tree_leaves(tree):
        devs = _extract_leaf_devices(leaf)
        if devs is None:
            _raise_chex_error(
                f"Leaf {leaf!r} is not placed on any device.",
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
        if not devs:
            _raise_chex_error(
                f"Leaf {leaf!r} has an empty devices() tuple.",
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
        if platforms and any(d.platform not in platforms for d in devs):
            _raise_chex_error(
                f"Leaf on platforms {[d.platform for d in devs]}, expected all in {platforms}.",
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
        if device is not None and any(not _devices_match(d, device) for d in devs):
            _raise_chex_error(
                f"Leaf device mismatch: got {devs}, expected {device}.",
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )


def assert_tree_is_on_host(
    tree: PyTree,
    allow_cpu_device: bool = True,
    allow_sharded_arrays: bool = False,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that all leaves in a PyTree reside in host memory (or CPU devices).

    Args:
        tree: The PyTree whose leaves are checked.
        allow_cpu_device: Whether arrays on 'cpu' devices are accepted as host-resident.
        allow_sharded_arrays: Whether sharded CPU arrays are permitted.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If any leaf resides on an accelerator or violates host constraints.
    """
    if not are_asserts_enabled():
        return
    for leaf in tree_leaves(tree):
        if not allow_sharded_arrays and _check_sharding(leaf):
            _raise_chex_error(
                f"Sharded array {leaf!r} is not allowed on host.",
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
        inner = leaf.value if isinstance(leaf, VariableLeafProtocol) else leaf
        if isinstance(inner, NestedToListArrayProtocol) and not isinstance(
            inner, (DevicesMethodProtocol, JaxNdarray, CompilerTensor)
        ):
            continue
        devs = _extract_leaf_devices(leaf)
        if devs is not None:
            if not allow_cpu_device and devs and all(d.platform == "cpu" for d in devs):
                _raise_chex_error(
                    f"CPU device array {leaf!r} is not allowed when allow_cpu_device=False.",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )
            if any(d.platform != "cpu" for d in devs):
                _raise_chex_error(
                    f"Leaf {leaf!r} resides on non-CPU device {[d.platform for d in devs]}.",
                    custom_message=custom_message,
                    custom_message_format_vars=custom_message_format_vars,
                    include_default_message=include_default_message,
                    exception_type=exception_type,
                )


def assert_tree_is_sharded(
    tree: PyTree,
    devices: Sequence[DeviceProtocol] | None = None,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> None:
    """Assert that all leaves of a PyTree are sharded across the specified devices.

    Args:
        tree: The PyTree whose leaves are inspected.
        devices: Optional sequence of expected devices in the sharding.
        custom_message: Optional user-supplied error message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include the default error message alongside custom_message.
        exception_type: Exception class to raise on failure.

    Raises:
        Exception: If any leaf is unsharded or sharded across different devices.
    """
    if not are_asserts_enabled():
        return
    for leaf in tree_leaves(tree):
        if not _check_sharding(leaf):
            _raise_chex_error(
                f"Tree leaf {leaf!r} is not sharded.",
                custom_message=custom_message,
                custom_message_format_vars=custom_message_format_vars,
                include_default_message=include_default_message,
                exception_type=exception_type,
            )
        if devices is not None:
            actual_set = _extract_sharding_device_set(leaf)
            if actual_set is not None:
                expected_set = frozenset(_coerce_device_item(d) for d in devices)
                if actual_set != expected_set:
                    _raise_chex_error(
                        f"Leaf sharded across {actual_set!r}, expected {expected_set!r}.",
                        custom_message=custom_message,
                        custom_message_format_vars=custom_message_format_vars,
                        include_default_message=include_default_message,
                        exception_type=exception_type,
                    )


__all__ = [
    "assert_devices_available",
    "assert_gpu_available",
    "assert_tpu_available",
    "assert_tree_is_on_device",
    "assert_tree_is_on_host",
    "assert_tree_is_sharded",
]
