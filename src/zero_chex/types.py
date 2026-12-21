"""Core type definitions, structural protocols, and concrete reference classes for zero_chex."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from types import EllipsisType
from typing import ClassVar, Protocol, TypeAlias, Union, runtime_checkable

import zero_jax.numpy as jnp
from ml_switcheroo_compiler.core import EagerMode as _EagerMode
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_ir import LogicalNode
from ml_switcheroo_types import (
    TREE_DEF_EQ,
    AuxKey,
    DimensionType,
    DType,
    Ok,
    PartitionSpec,
    PyTreeNodeTypeclass,
    SymInt,
    SymNode,
    TensorShape,
    TensorSpec,
    TreeDef,
)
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
from zero_jax.numpy import ndarray as JaxNdarray
from zero_jax.sharding import NamedSharding, SingleDeviceSharding

ShapeDim: TypeAlias = DimensionType


@runtime_checkable
class TaylorScalarProtocol(Protocol):
    """Protocol for forward-mode Taylor polynomial scalars supporting float conversion."""

    def __float__(self) -> float:
        """Return the primal floating-point value."""
        ...


Scalar: TypeAlias = int | float | complex | bool
NestedScalarSequence: TypeAlias = Sequence[Union[Scalar, "NestedScalarSequence"]]


@runtime_checkable
class DTypeLikeProtocol(Protocol):
    """Protocol for objects exposing a data type name."""

    @property
    def name(self) -> str:
        """Return the canonical string name of the data type."""
        ...


@runtime_checkable
class DeviceProtocol(Protocol):
    """Protocol for compute device descriptors."""

    @property
    def platform(self) -> str:
        """Return the hardware platform identifier (e.g., 'cpu', 'gpu', 'tpu')."""
        ...

    @property
    def id(self) -> int:
        """Return the numerical device identifier."""
        ...


@runtime_checkable
class ShardingProtocol(Protocol):
    """Protocol for array sharding descriptors."""

    @property
    def device_set(self) -> frozenset[DeviceProtocol]:
        """Return the set of devices across which an array is sharded."""
        ...

    @property
    def is_fully_replicated(self) -> bool:
        """Return True if the array is replicated across all devices."""
        ...


@runtime_checkable
class ToListProtocol(Protocol):
    """Protocol for array objects exposing a zero-argument `to_list()` method."""

    def to_list(self) -> Sequence[Scalar]:
        """Return the flattened scalar elements of the array."""
        ...


@runtime_checkable
class NestedToListArrayProtocol(Protocol):
    """Protocol for array-like buffers exposing `shape`, `dtype`, and nested `tolist()`."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the dimensions of the array buffer as a tuple of integers."""
        ...

    @property
    def dtype(self) -> DType | CompilerDType | DTypeLikeProtocol | str | type[Scalar]:
        """Return the element data type of the array buffer."""
        ...

    def tolist(self) -> NestedScalarSequence | Scalar:
        """Return the nested Python list (or 0-D scalar) representation of the buffer."""
        ...


@runtime_checkable
class ArrayMetadataDescriptorProtocol(Protocol):
    """Protocol for array metadata descriptors exposing `shape` and `dtype`."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape tuple recorded in the metadata descriptor."""
        ...

    @property
    def dtype(self) -> DType | CompilerDType | DTypeLikeProtocol | str | type[Scalar]:
        """Return the dtype recorded in the metadata descriptor."""
        ...


@runtime_checkable
class MetadataArrayProtocol(Protocol):
    """Protocol for external or shared-memory array handles exposing a `.metadata` descriptor."""

    @property
    def metadata(self) -> ArrayMetadataDescriptorProtocol:
        """Return the array metadata descriptor carrying `shape` and `dtype`."""
        ...


@runtime_checkable
class ArrayProtocol(Protocol):
    """Protocol for n-dimensional array and tensor objects."""

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the dimensions of the array as a tuple of integers."""
        ...

    @property
    def dtype(self) -> DType | CompilerDType | DTypeLikeProtocol | str | type[Scalar]:
        """Return the element data type of the array."""
        ...

    @property
    def size(self) -> int:
        """Return the total number of elements in the array."""
        ...

    @property
    def ndim(self) -> int:
        """Return the number of dimensions (rank) of the array."""
        ...


@runtime_checkable
class VariableLeafProtocol(Protocol):
    """Protocol for Variable leaf containers wrapping an inner array or scalar value."""

    @property
    def value(self) -> PyTree:
        """Return the underlying array or scalar value stored in the variable."""
        ...

    def copy(self) -> VariableLeafProtocol:
        """Return a shallow copy of the variable container."""
        ...

    def replace(self, value: PyTree | None = None) -> VariableLeafProtocol:
        """Return a new variable container with an updated value.

        Args:
            value: Optional replacement value for the variable container.

        Returns:
            A new VariableLeafProtocol instance.
        """
        ...


@runtime_checkable
class MetadataVariableLeafProtocol(VariableLeafProtocol, Protocol):
    """Protocol for Variable leaf containers carrying a metadata mapping (such as sharding axes)."""

    @property
    def metadata(self) -> Mapping[str, PyTree]:
        """Return the metadata mapping attached to the variable container."""
        ...


@runtime_checkable
class NamedTuplePyTreeProtocol(Protocol):
    """Protocol for NamedTuple PyTree containers exposing `_fields` and `_make`."""

    @property
    def _fields(self) -> tuple[str, ...]:
        """Return the tuple of field names in the NamedTuple."""
        ...

    @classmethod
    def _make(cls, iterable: Sequence[PyTree]) -> NamedTuplePyTreeProtocol:
        """Construct a new NamedTuple instance from a sequence of field values.

        Args:
            iterable: Sequence of field values matching `_fields`.

        Returns:
            Reconstructed NamedTuple instance.
        """
        ...

    def __len__(self) -> int:
        """Return the number of fields in the NamedTuple."""
        ...

    def __iter__(self) -> Iterator[PyTree]:
        """Iterate over the field values in the NamedTuple."""
        ...


@runtime_checkable
class StateMappingProtocol(Protocol):
    """Protocol for custom immutable or state mapping PyTree containers."""

    def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
        """Initialize the mapping container from a dictionary of child entries.

        Args:
            mapping: Optional mapping of string keys to child PyTree values.
        """
        ...

    def keys(self) -> Iterable[DictKey]:
        """Return an iterable over the mapping keys.

        Returns:
            An iterable of DictKey keys.
        """
        ...

    def __getitem__(self, key: DictKey) -> PyTree:
        """Retrieve a child PyTree value by key.

        Args:
            key: Key identifying the child PyTree entry.

        Returns:
            The child PyTree value associated with key.
        """
        ...

    def __len__(self) -> int:
        """Return the number of entries in the mapping."""
        ...

    def __iter__(self) -> Iterator[DictKey]:
        """Iterate over the keys in the mapping."""
        ...


@runtime_checkable
class ShapeOnlyProtocol(Protocol):
    """Protocol for lightweight array-like objects that expose at least a shape tuple."""

    @property
    def shape(self) -> tuple[ShapeDim, ...] | TensorShape:
        """Return the shape tuple of the array-like object."""
        ...


@runtime_checkable
class DTypeAttrProtocol(Protocol):
    """Protocol for objects that expose a dtype attribute."""

    @property
    def dtype(self) -> DType | CompilerDType | DTypeLikeProtocol | str | type[Scalar]:
        """Return the dtype of the object."""
        ...


@runtime_checkable
class DevicesMethodProtocol(Protocol):
    """Protocol for objects that expose a devices() method."""

    def devices(self) -> Sequence[DeviceProtocol]:
        """Return the devices associated with the object."""
        ...


@runtime_checkable
class ShardingAttrProtocol(Protocol):
    """Protocol for objects that expose a sharding attribute."""

    @property
    def sharding(self) -> ShardingProtocol | None:
        """Return the sharding attribute of the object."""
        ...


@runtime_checkable
class DataclassInstanceProtocol(Protocol):
    """Protocol representing a standard Python dataclass instance."""

    __dataclass_fields__: ClassVar[dict[str, dataclasses.Field[PyTree]]]


@runtime_checkable
class MappableDataclassProtocol(Protocol):
    """Protocol for dataclasses registered with mappable dictionary-like access."""

    def chex_mappable_fields(self) -> tuple[str, ...]:
        """Return the ordered tuple of field names in the dataclass."""
        ...

    def chex_field_values(self) -> tuple[PyTree, ...]:
        """Return the ordered tuple of field values in the dataclass."""
        ...


class Device:
    """Concrete compute device descriptor implementing DeviceProtocol backed by Tier-0 Device."""

    def __init__(self, platform: str = "cpu", id: int = 0) -> None:
        """Initialize a Device descriptor backed by Tier-0 ``ml_switcheroo_types.device.Device``.

        Args:
            platform: The device platform name ('cpu', 'gpu', or 'tpu').
            id: The integer device index.
        """
        parsed = parse_device_spec(f"{platform}:{id}")
        self._tier0_device: Tier0Device | None = parsed.value if isinstance(parsed, Ok) else None
        self._platform = platform
        self._id = id

    @classmethod
    def from_tier0_device(cls, tier0_dev: Tier0Device) -> Device:
        """Construct a Chex ``Device`` from a Tier-0 ``ml_switcheroo_types.device.Device``.

        Args:
            tier0_dev: Canonical Tier-0 ``Device`` instance.

        Returns:
            Corresponding Chex ``Device`` normalizing ``cuda``/``rocm`` to ``'gpu'``.
        """
        plat = "gpu" if tier0_dev.device_type in (DeviceType.CUDA, DeviceType.ROCM) else tier0_dev.device_type.value
        return cls(platform=plat, id=tier0_dev.index)

    def to_tier0_device(self) -> Tier0Device | None:
        """Return the backing Tier-0 ``ml_switcheroo_types.device.Device`` when representable.

        Returns:
            Tier-0 ``Device`` instance or ``None`` for synthetic unknown platforms.
        """
        return self._tier0_device

    @property
    def platform(self) -> str:
        """Return the hardware platform identifier.

        Returns:
            The platform name string.
        """
        return self._platform

    @property
    def id(self) -> int:
        """Return the numerical device identifier.

        Returns:
            The integer device ID.
        """
        return self._id

    def __eq__(self, other: PyTree | PyTreeDef) -> bool:
        """Compare two Device instances for structural equality via Tier-0 ``DEVICE_EQ``.

        Args:
            other: Another device to compare against.

        Returns:
            True if both have identical platform and id.
        """
        if isinstance(other, Device) and self._tier0_device is not None and other._tier0_device is not None:
            return self._platform == other._platform and TIER0_DEVICE_EQ.eq(self._tier0_device, other._tier0_device)
        if isinstance(other, DeviceProtocol):
            return self._platform == other.platform and self._id == other.id
        return False

    def __hash__(self) -> int:
        """Compute hash for the Device instance.

        Returns:
            Integer hash value.
        """
        return hash((self._platform, self._id))

    def __repr__(self) -> str:
        """Return string representation of the Device.

        Returns:
            Formatted string representation.
        """
        return f"Device(platform={self._platform!r}, id={self._id})"


class PmapSharding:
    """Concrete sharding descriptor representing PMAP-style device sharding."""

    def __init__(
        self,
        devices: Sequence[DeviceProtocol] = (),
        is_fully_replicated: bool = False,
    ) -> None:
        """Initialize a PmapSharding descriptor.

        Args:
            devices: Sequence of devices participating in the sharding.
            is_fully_replicated: Whether the array is fully replicated.
        """
        resolved = tuple(devices) if devices else (Device("cpu", 0),)
        self._device_set: frozenset[DeviceProtocol] = frozenset(resolved)
        self._is_fully_replicated = is_fully_replicated

    @property
    def device_set(self) -> frozenset[DeviceProtocol]:
        """Return the frozenset of devices in this sharding.

        Returns:
            Frozenset of DeviceProtocol instances.
        """
        return self._device_set

    @property
    def is_fully_replicated(self) -> bool:
        """Return whether the sharding is fully replicated.

        Returns:
            True if fully replicated, False otherwise.
        """
        return self._is_fully_replicated


def _unflatten_to_nested(
    flat: Sequence[Scalar],
    shape: tuple[int, ...],
) -> NestedScalarSequence | Scalar:
    """Reconstruct a nested Python list (or scalar if 0-D) from flat elements and shape.

    Args:
        flat: Flat sequence of scalar elements.
        shape: Target shape tuple.

    Returns:
        Scalar if shape is empty, or nested list matching shape.
    """
    if not shape:
        return flat[0] if flat else 0.0
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = math.prod(shape[1:])
    if stride == 0:
        return [_unflatten_to_nested((), shape[1:]) for _ in range(shape[0])]
    return [_unflatten_to_nested(flat[i * stride : (i + 1) * stride], shape[1:]) for i in range(shape[0])]


def _flatten_nested_data(
    data: NestedScalarSequence | Scalar | JaxNdarray | CompilerTensor | NestedToListArrayProtocol | ArrayProtocol,
) -> tuple[list[Scalar], tuple[int, ...]]:
    """Recursively flatten a scalar, array, or nested sequence of scalars and infer its shape.

    Args:
        data: A scalar, array, or nested sequence of scalars.

    Returns:
        A tuple of (flat_scalar_list, inferred_shape_tuple).

    Raises:
        ValueError: If nested sequences have ragged (inconsistent) sub-shapes.
    """
    if isinstance(data, CompilerTensor):
        raw_arr: NestedScalarSequence | Scalar = data.to_backend_array().tolist()
        if isinstance(raw_arr, (int, float, complex, bool)):
            return [raw_arr], tuple(int(d) for d in data.shape)
        flat_ct, _ = _flatten_nested_data(raw_arr)
        return flat_ct, tuple(int(d) for d in data.shape)
    if isinstance(data, ArrayProtocol) and isinstance(data, ToListProtocol):
        return list(data.to_list()), tuple(int(d) for d in data.shape)
    if isinstance(data, JaxNdarray):
        raw_jax: NestedScalarSequence | Scalar = data._tensor.to_backend_array().tolist()
        if isinstance(raw_jax, (int, float, complex, bool)):
            return [raw_jax], tuple(int(d) for d in data.shape)
        flat_jax, _ = _flatten_nested_data(raw_jax)
        return flat_jax, tuple(int(d) for d in data.shape)
    if isinstance(data, NestedToListArrayProtocol):
        nested = data.tolist()
        if isinstance(nested, (int, float, complex, bool)):
            return [nested], tuple(int(d) for d in data.shape)
        flat_arr, _ = _flatten_nested_data(nested)
        return flat_arr, tuple(int(d) for d in data.shape)
    if isinstance(data, (int, float, complex, bool)):
        return [data], ()
    if not isinstance(data, Sequence) or not data:
        return [], (0,)
    flat_items: list[Scalar] = []
    sub_shapes: list[tuple[int, ...]] = []
    for elem in data:
        sub_flat, sub_shape = _flatten_nested_data(elem)
        flat_items.extend(sub_flat)
        sub_shapes.append(sub_shape)
    first_sub = sub_shapes[0]
    if any(s != first_sub for s in sub_shapes[1:]):
        raise ValueError(f"Ragged nested sequence shapes are not allowed: {sub_shapes}")
    return flat_items, (len(data),) + first_sub


class ZeroArray:
    """Pure-Python n-dimensional array implementation satisfying ArrayProtocol."""

    def __init__(
        self,
        data: NestedScalarSequence | Scalar | JaxNdarray | CompilerTensor | NestedToListArrayProtocol | ArrayProtocol,
        shape: Sequence[int] | TensorShape | None = None,
        dtype: DType | CompilerDType | DTypeLikeProtocol | str | type[Scalar] | None = None,
        device: DeviceProtocol | Sequence[DeviceProtocol] | None = None,
        sharding: ShardingProtocol | None = None,
    ) -> None:
        """Initialize a ZeroArray instance.

        Args:
            data: Scalar, array, or (optionally nested) sequence of scalar elements.
            shape: Explicit shape tuple or TensorShape. If None, inferred from data.
            dtype: Data type of the array elements (inferred from array data if None).
            device: Device or sequence of devices where the array resides.
            sharding: Optional sharding descriptor for distributed arrays.

        Raises:
            ValueError: If explicit shape is incompatible with the number of provided elements.
        """
        self._flat, inferred_shape = _flatten_nested_data(data)

        if isinstance(shape, TensorShape):
            self._shape: tuple[int, ...] = shape.static_shape
        elif shape is not None:
            self._shape = tuple(shape)
        else:
            self._shape = inferred_shape
        expected_size = math.prod(self._shape) if self._shape else 1
        if len(self._flat) == 1 and expected_size > 1:
            self._flat = self._flat * expected_size
        elif expected_size == 0:
            self._flat = []
        elif len(self._flat) != expected_size:
            raise ValueError(f"cannot reshape array of size {len(self._flat)} into shape {self._shape}")

        if dtype is not None:
            self._dtype: DType | CompilerDType | DTypeLikeProtocol | str | type[Scalar] = dtype
        elif isinstance(data, (JaxNdarray, CompilerTensor, NestedToListArrayProtocol, ArrayProtocol)):
            self._dtype = str(data.dtype).split(".")[-1].lower()
        else:
            self._dtype = DType.float32
        if device is None:
            self._devices: tuple[DeviceProtocol, ...] = (Device("cpu", 0),)
        elif isinstance(device, DeviceProtocol):
            self._devices = (device,)
        else:
            self._devices = tuple(device)
        self._sharding = sharding

    @classmethod
    def from_jax_array(
        cls,
        arr: JaxNdarray | CompilerTensor | NestedToListArrayProtocol | ArrayProtocol,
        device: DeviceProtocol | Sequence[DeviceProtocol] | None = None,
        sharding: ShardingProtocol | None = None,
    ) -> ZeroArray:
        """Construct a ZeroArray from a zero_jax.numpy.ndarray or structural array.

        Args:
            arr: Source zero_jax.numpy.ndarray, CompilerTensor, NestedToListArrayProtocol, or ArrayProtocol.
            device: Optional device override.
            sharding: Optional sharding override.

        Returns:
            ZeroArray preserving the source array's values, shape, and dtype.
        """
        return cls(arr, shape=tuple(int(d) for d in arr.shape), device=device, sharding=sharding)

    def to_jax_array(self) -> JaxNdarray:
        """Convert this ZeroArray into a zero_jax.numpy.ndarray with matching shape and dtype.

        Returns:
            A zero_jax.numpy.ndarray with identical elements, shape, and dtype.
        """
        dt_str = (
            self._dtype.value
            if isinstance(self._dtype, (DType, CompilerDType))
            else (
                self._dtype.name
                if isinstance(self._dtype, DTypeLikeProtocol)
                else (
                    "int32"
                    if self._dtype is int
                    else (
                        "bool"
                        if self._dtype is bool
                        else ("complex64" if self._dtype is complex else str(self._dtype).split(".")[-1].lower())
                    )
                )
            )
        )
        raw_nested = self.tolist()
        with _EagerMode():
            raw_jax_arr = jnp.ndarray(_compiler_array(raw_nested, dtype=dt_str))
        if raw_jax_arr.shape != self._shape:
            return raw_jax_arr.reshape(self._shape)
        return raw_jax_arr

    @classmethod
    def from_tensor_spec(
        cls,
        spec: TensorSpec,
        device: DeviceProtocol | Sequence[DeviceProtocol] | None = None,
        sharding: ShardingProtocol | None = None,
    ) -> ZeroArray:
        """Create a ZeroArray matching an ml-switcheroo-ir TensorSpec.

        Args:
            spec: TensorSpec providing static shape and dtype.
            device: Optional device placement.
            sharding: Optional sharding descriptor.

        Returns:
            A zero-initialized ZeroArray matching spec.
        """
        return cls.zeros(spec.static_shape, dtype=spec.dtype, device=device, sharding=sharding)

    @classmethod
    def zeros(
        cls,
        shape: int | Sequence[int] | TensorShape,
        dtype: DType | DTypeLikeProtocol | str | type[Scalar] = DType.float32,
        device: DeviceProtocol | Sequence[DeviceProtocol] | None = None,
        sharding: ShardingProtocol | None = None,
    ) -> ZeroArray:
        """Create a ZeroArray filled with zeros.

        Args:
            shape: Dimension integer, sequence of dimension integers, or TensorShape.
            dtype: Desired data type of the array.
            device: Optional device placement.
            sharding: Optional sharding configuration.

        Returns:
            A new ZeroArray filled with 0.0 or 0.
        """
        if isinstance(shape, TensorShape):
            shape_tuple = shape.static_shape
        elif isinstance(shape, int):
            shape_tuple = (shape,)
        else:
            shape_tuple = tuple(shape)
        fill: Scalar = 0 if dtype in (DType.int32, DType.int64, int, "int32", "int64") else 0.0
        total = math.prod(shape_tuple) if shape_tuple else 1
        return cls([fill] * total, shape=shape_tuple, dtype=dtype, device=device, sharding=sharding)

    @classmethod
    def ones(
        cls,
        shape: int | Sequence[int] | TensorShape,
        dtype: DType | DTypeLikeProtocol | str | type[Scalar] = DType.float32,
        device: DeviceProtocol | Sequence[DeviceProtocol] | None = None,
        sharding: ShardingProtocol | None = None,
    ) -> ZeroArray:
        """Create a ZeroArray filled with ones.

        Args:
            shape: Dimension integer, sequence of dimension integers, or TensorShape.
            dtype: Desired data type of the array.
            device: Optional device placement.
            sharding: Optional sharding configuration.

        Returns:
            A new ZeroArray filled with 1.0 or 1.
        """
        if isinstance(shape, TensorShape):
            shape_tuple = shape.static_shape
        elif isinstance(shape, int):
            shape_tuple = (shape,)
        else:
            shape_tuple = tuple(shape)
        fill: Scalar = 1 if dtype in (DType.int32, DType.int64, int, "int32", "int64") else 1.0
        total = math.prod(shape_tuple) if shape_tuple else 1
        return cls([fill] * total, shape=shape_tuple, dtype=dtype, device=device, sharding=sharding)

    def to_tensor_spec(self) -> TensorSpec:
        """Convert this ZeroArray's metadata into an ml-switcheroo-ir TensorSpec.

        Returns:
            TensorSpec with matching shape and normalized DType.
        """
        norm_dt = self._dtype if isinstance(self._dtype, DType) else DType.float32
        if isinstance(self._dtype, str):
            norm_dt = DType.from_str(self._dtype)
        elif self._dtype is int:
            norm_dt = DType.int32
        elif self._dtype is bool:
            norm_dt = DType.bool
        elif self._dtype is complex:
            norm_dt = DType.complex64
        return TensorSpec(shape=self._shape, dtype=norm_dt)

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the shape tuple of the array.

        Returns:
            Tuple of dimension sizes.
        """
        return self._shape

    @property
    def dtype(self) -> DType | CompilerDType | DTypeLikeProtocol | str | type[Scalar]:
        """Return the data type of the array.

        Returns:
            The array data type.
        """
        return self._dtype

    @property
    def size(self) -> int:
        """Return the total number of elements in the array.

        Returns:
            Product of all dimensions in shape.
        """
        return math.prod(self._shape) if self._shape else 1

    @property
    def ndim(self) -> int:
        """Return the rank (number of dimensions) of the array.

        Returns:
            Length of the shape tuple.
        """
        return len(self._shape)

    @property
    def sharding(self) -> ShardingProtocol | None:
        """Return the sharding configuration of the array.

        Returns:
            ShardingProtocol instance or None.
        """
        return self._sharding

    def devices(self) -> Sequence[DeviceProtocol]:
        """Return the devices on which this array is placed.

        Returns:
            Tuple of DeviceProtocol instances.
        """
        return self._devices

    def to_list(self) -> list[Scalar]:
        """Return a flat list of the scalar elements in the array.

        Returns:
            List of scalar values.
        """
        return list(self._flat)

    def tolist(self) -> NestedScalarSequence | Scalar:
        """Return the nested Python list (or scalar if 0-D) matching self.shape.

        Returns:
            Nested Python list of scalars or scalar value.
        """
        return _unflatten_to_nested(self._flat, self._shape)

    def __iter__(self) -> Iterator[Scalar]:
        """Iterate over the flat scalar elements of the array.

        Returns:
            Iterator over scalar elements.
        """
        return iter(self._flat)

    def __len__(self) -> int:
        """Return the size of the leading dimension.

        Returns:
            Leading dimension length.

        Raises:
            TypeError: If the array is 0-dimensional.
        """
        if not self._shape:
            raise TypeError("len() of unsized 0-D ZeroArray")
        return self._shape[0]

    def __eq__(self, other: PyTree | PyTreeDef) -> bool:
        """Check structural and value equality with another array or scalar.

        Args:
            other: Another ZeroArray, ArrayProtocol, or Scalar.

        Returns:
            True if shapes and all elements are equal.
        """
        if isinstance(other, ArrayProtocol) and isinstance(other, ToListProtocol):
            return self._shape == other.shape and self._flat == list(other.to_list())
        if isinstance(other, (JaxNdarray, NestedToListArrayProtocol)):
            other_flat, other_shape = _flatten_nested_data(other)
            return self._shape == other_shape and self._flat == other_flat
        if isinstance(other, (int, float, complex, bool)) and self.size == 1:
            return self._flat[0] == other
        return False

    def __hash__(self) -> int:
        """Compute hash for ZeroArray based on shape and flat values.

        Returns:
            Integer hash value.
        """
        return hash((self._shape, tuple(self._flat)))

    def __repr__(self) -> str:
        """Return string representation of the ZeroArray.

        Returns:
            Formatted string representation.
        """
        return f"ZeroArray(shape={self._shape}, dtype={self._dtype!r}, data={self._flat!r})"


DictKey: TypeAlias = str | int | tuple[str | int, ...]
CustomNodeType: TypeAlias = (
    type[MappableDataclassProtocol]
    | type[DataclassInstanceProtocol]
    | type[NamedTuplePyTreeProtocol]
    | type[StateMappingProtocol]
)


class PyTreeDef:
    """Structural definition of a flattened PyTree hierarchy."""

    def __init__(
        self,
        node_type: str = "leaf",
        keys: tuple[DictKey, ...] = (),
        children: tuple[PyTreeDef, ...] = (),
        custom_cls: CustomNodeType | None = None,
        aux_data: PyTree = None,
    ) -> None:
        """Initialize a PyTreeDef node.

        Args:
            node_type: Identifier for the container kind ('leaf', 'list', 'tuple', 'dict', 'custom').
            keys: Mapping or field keys associated with children.
            children: Child PyTreeDef structures.
            custom_cls: Registered custom dataclass, NamedTuple, or State mapping type if applicable.
            aux_data: Optional immutable auxiliary payload preserved for custom registered PyTree nodes.
        """
        self._node_type = node_type
        self._keys = keys
        self._children = children
        self._custom_cls = custom_cls
        self._aux_data = aux_data

    @property
    def node_type(self) -> str:
        """Return the node container type string.

        Returns:
            Container type identifier.
        """
        return self._node_type

    @property
    def keys(self) -> tuple[DictKey, ...]:
        """Return the keys associated with child nodes.

        Returns:
            Tuple of string, integer, or tuple keys.
        """
        return self._keys

    @property
    def children(self) -> tuple[PyTreeDef, ...]:
        """Return the child PyTreeDef definitions.

        Returns:
            Tuple of child PyTreeDef instances.
        """
        return self._children

    @property
    def custom_cls(self) -> CustomNodeType | None:
        """Return the custom container class type if applicable.

        Returns:
            Custom class type or None.
        """
        return self._custom_cls

    @property
    def aux_data(self) -> PyTree:
        """Return the immutable auxiliary payload associated with a custom registered PyTree node.

        Returns:
            Stored auxiliary PyTree payload or None.
        """
        return self._aux_data

    @property
    def num_leaves(self) -> int:
        """Return the total number of leaf nodes represented by this PyTreeDef.

        Returns:
            Integer leaf count.
        """
        if self._node_type == "leaf":
            return 1
        return sum(child.num_leaves for child in self._children)

    def to_tree_def(self) -> TreeDef:
        """Project this ``PyTreeDef`` onto a Tier-0 ``ml_switcheroo_types.pytree.TreeDef`` witness.

        Returns:
            Corresponding immutable Tier-0 ``TreeDef`` structure.
        """
        node_cls: type = (
            type(None)
            if self._node_type == "leaf"
            else (
                list
                if self._node_type == "list"
                else (
                    tuple
                    if self._node_type == "tuple"
                    else (dict if self._node_type == "dict" else (self._custom_cls or tuple))
                )
            )
        )
        normalized_keys: tuple[AuxKey, ...] | None = (
            tuple(k if isinstance(k, (str, int)) else str(k) for k in self._keys) if self._keys else None
        )
        return TreeDef(
            node_type=node_cls,
            children_defs=tuple(child.to_tree_def() for child in self._children),
            keys=normalized_keys,
            aux_data=self._node_type,
        )

    def matches_tree_def(self, other: PyTreeDef) -> bool:
        """Compare structural PyTree equivalence via Tier-0 ``TREE_DEF_EQ``.

        Args:
            other: Another ``PyTreeDef`` instance.

        Returns:
            True if both project to equal Tier-0 ``TreeDef`` descriptors.
        """
        return TREE_DEF_EQ.eq(self.to_tree_def(), other.to_tree_def())

    def __eq__(self, other: PyTree | PyTreeDef) -> bool:
        """Compare two PyTreeDef structures for exact structural equivalence.

        Args:
            other: Another PyTreeDef to compare with.

        Returns:
            True if both represent the exact same PyTree container structure.
        """
        if not isinstance(other, PyTreeDef):
            return False
        return (
            self._node_type == other.node_type
            and self._keys == other.keys
            and self._children == other.children
            and self._custom_cls == other.custom_cls
        )

    def __hash__(self) -> int:
        """Compute hash of the PyTreeDef structure.

        Returns:
            Integer hash value.
        """
        return hash((self._node_type, self._keys, self._children, self._custom_cls))

    def __repr__(self) -> str:
        """Return string representation of the PyTreeDef.

        Returns:
            Formatted string representation.
        """
        if self._node_type == "leaf":
            return "PyTreeDef(*)"
        child_str = ", ".join(repr(c) for c in self._children)
        return f"PyTreeDef({self._node_type}[{self._keys!r}]({child_str}))"


class ChexifyChecks:
    """Collection of check categories supported by chexify."""

    user: frozenset[str] = frozenset({"user"})
    nan: frozenset[str] = frozenset({"nan"})
    index: frozenset[str] = frozenset({"index"})
    div: frozenset[str] = frozenset({"div"})
    float: frozenset[str] = nan | div
    automatic: frozenset[str] = nan | index | div
    all: frozenset[str] = user | nan | index | div


Array: TypeAlias = (
    ZeroArray
    | CompilerTensor
    | ProxyTensor
    | JaxNdarray
    | NestedToListArrayProtocol
    | ArrayMetadataDescriptorProtocol
    | ArrayProtocol
    | ShapeOnlyProtocol
    | TensorSpec
    | LogicalNode
)
ArrayBatched: TypeAlias = Array
ArrayDevice: TypeAlias = Array
ArrayNumpy: TypeAlias = Array
ArraySharded: TypeAlias = ZeroArray | ShardingAttrProtocol | Array
Numeric: TypeAlias = (
    Array
    | MetadataArrayProtocol
    | VariableLeafProtocol
    | MetadataVariableLeafProtocol
    | Scalar
    | TaylorScalarProtocol
    | SymInt
    | SymNode
)
Shape: TypeAlias = Sequence[ShapeDim] | TensorShape
ArrayDType: TypeAlias = DType | CompilerDType | DTypeLikeProtocol | str | type[Scalar] | type[str]
PRNGKey: TypeAlias = tuple[int, int] | Array
LeafValue: TypeAlias = (
    Numeric
    | str
    | None
    | DeviceProtocol
    | DevicesMethodProtocol
    | ShardingAttrProtocol
    | DTypeAttrProtocol
    | DataclassInstanceProtocol
    | ToListProtocol
)

ArrayTree: TypeAlias = Union[
    LeafValue,
    Iterable["ArrayTree"],
    Mapping[DictKey, "ArrayTree"],
    MappableDataclassProtocol,
    DataclassInstanceProtocol,
    NamedTuplePyTreeProtocol,
    StateMappingProtocol,
]
ArrayDeviceTree: TypeAlias = Union[
    LeafValue,
    Iterable["ArrayDeviceTree"],
    Mapping[DictKey, "ArrayDeviceTree"],
    MappableDataclassProtocol,
    DataclassInstanceProtocol,
    NamedTuplePyTreeProtocol,
    StateMappingProtocol,
]
ArrayNumpyTree: TypeAlias = Union[
    LeafValue,
    Iterable["ArrayNumpyTree"],
    Mapping[DictKey, "ArrayNumpyTree"],
    MappableDataclassProtocol,
    DataclassInstanceProtocol,
    NamedTuplePyTreeProtocol,
    StateMappingProtocol,
]
PyTree: TypeAlias = Union[
    LeafValue,
    Iterable["PyTree"],
    Mapping[DictKey, "PyTree"],
    MappableDataclassProtocol,
    DataclassInstanceProtocol,
    NamedTuplePyTreeProtocol,
    StateMappingProtocol,
]

TDimMatcher: TypeAlias = int | set[int] | tuple[int, ...] | str | SymInt | SymNode | EllipsisType | None
TShapeMatcher: TypeAlias = Sequence[TDimMatcher]


def is_scalar(val: PyTree) -> bool:
    """Check whether a value is a Python scalar or 0-D array.

    Args:
        val: Value to inspect.

    Returns:
        True if val is a Python int, float, complex, bool, SymInt, or 0-D array.
    """
    if isinstance(val, VariableLeafProtocol):
        return is_scalar(val.value)
    if isinstance(val, (int, float, complex, bool, SymInt, SymNode)):
        return True
    if isinstance(val, TensorSpec):
        return len(val.shape) == 0
    if isinstance(val, (ArrayProtocol, NestedToListArrayProtocol)):
        return val.shape == ()
    if isinstance(val, MetadataArrayProtocol) and isinstance(val.metadata, ArrayMetadataDescriptorProtocol):
        return tuple(val.metadata.shape) == ()
    if isinstance(val, ShapeOnlyProtocol):
        raw_s = val.shape
        return (len(raw_s.dims) == 0) if isinstance(raw_s, TensorShape) else (raw_s == ())
    return False


def is_array(val: PyTree) -> bool:
    """Check whether a value satisfies structural array protocols, VariableLeafProtocol, or TensorSpec.

    Args:
        val: Value to inspect.

    Returns:
        True if val implements ArrayProtocol, VariableLeafProtocol, NestedToListArrayProtocol,
        MetadataArrayProtocol, ArrayMetadataDescriptorProtocol, or TensorSpec.
    """
    if isinstance(val, MetadataArrayProtocol) and isinstance(val.metadata, ArrayMetadataDescriptorProtocol):
        return True
    return isinstance(
        val,
        (
            ArrayProtocol,
            ProxyTensor,
            VariableLeafProtocol,
            NestedToListArrayProtocol,
            ArrayMetadataDescriptorProtocol,
            TensorSpec,
        ),
    )


__all__ = [
    "Array",
    "ArrayBatched",
    "ArrayDType",
    "ArrayDevice",
    "ArrayDeviceTree",
    "ArrayMetadataDescriptorProtocol",
    "ArrayNumpy",
    "ArrayNumpyTree",
    "ArrayProtocol",
    "ArraySharded",
    "ArrayTree",
    "ChexifyChecks",
    "CompilerDType",
    "CompilerTensor",
    "CustomNodeType",
    "DType",
    "DTypeAttrProtocol",
    "DTypeLikeProtocol",
    "DataclassInstanceProtocol",
    "Device",
    "DeviceProtocol",
    "DeviceType",
    "DevicesMethodProtocol",
    "DictKey",
    "EllipsisType",
    "JaxNdarray",
    "LeafValue",
    "MappableDataclassProtocol",
    "MetadataArrayProtocol",
    "MetadataVariableLeafProtocol",
    "NamedSharding",
    "NamedTuplePyTreeProtocol",
    "NestedScalarSequence",
    "NestedToListArrayProtocol",
    "Numeric",
    "PRNGKey",
    "PartitionSpec",
    "PmapSharding",
    "ProxyTensor",
    "PyTree",
    "PyTreeDef",
    "PyTreeNodeTypeclass",
    "Scalar",
    "Shape",
    "ShapeDim",
    "ShapeOnlyProtocol",
    "ShardingAttrProtocol",
    "ShardingProtocol",
    "SingleDeviceSharding",
    "StateMappingProtocol",
    "SymInt",
    "SymNode",
    "TDimMatcher",
    "TIER0_DEVICE_EQ",
    "TREE_DEF_EQ",
    "TShapeMatcher",
    "TaylorScalarProtocol",
    "TensorShape",
    "TensorSpec",
    "Tier0Device",
    "ToListProtocol",
    "TreeDef",
    "VariableLeafProtocol",
    "ZeroArray",
    "is_array",
    "is_scalar",
    "parse_device_spec",
]
