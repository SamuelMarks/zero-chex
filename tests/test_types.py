"""Tests for zero_chex type definitions, protocols, Device, PmapSharding, ZeroArray, and PyTreeDef."""

from __future__ import annotations

import pytest
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_types import (
    TREE_DEF_EQ,
    DeviceType,
    DType,
    Ok,
    PyTreeNodeTypeclass,
    TensorShape,
    TensorSpec,
    TreeDef,
    parse_device_spec,
)
from ml_switcheroo_types.device import Device as Tier0Device

from zero_chex import (
    Array,
    ArrayBatched,
    ArrayDevice,
    ArrayDeviceTree,
    ArrayDType,
    ArrayNumpy,
    ArrayNumpyTree,
    ArraySharded,
    ArrayTree,
    ChexifyChecks,
    Device,
    Numeric,
    PRNGKey,
    PyTreeDef,
    Scalar,
    Shape,
)
from zero_chex.types import (
    ArrayProtocol,
    DeviceProtocol,
    PmapSharding,
    ShardingAttrProtocol,
    ShardingProtocol,
    ZeroArray,
    is_array,
    is_scalar,
)


def test_public_type_aliases_and_checks() -> None:
    """Verify exported Chex type aliases and ChexifyChecks constants with concrete runtime instances."""
    sample_arr: Array = ZeroArray([1.0, 2.0], shape=(2,))
    sample_batched: ArrayBatched = ZeroArray([[1.0, 2.0]], shape=(1, 2))
    sample_device_arr: ArrayDevice = ZeroArray([1.0], device=Device("gpu", 0))
    sample_device_tree: ArrayDeviceTree = {"w": sample_device_arr}
    sample_dtype: ArrayDType = DType.float32
    sample_np: ArrayNumpy = sample_arr
    sample_np_tree: ArrayNumpyTree = [sample_np]
    sample_sharded: ArraySharded = ZeroArray([1.0], sharding=PmapSharding())
    sample_tree: ArrayTree = {"a": sample_arr, "b": [sample_batched]}
    sample_num: Numeric = 3.14
    sample_key: PRNGKey = (0, 42)
    sample_scalar: Scalar = 7
    sample_shape: Shape = (2, 3)

    assert isinstance(sample_arr, ArrayProtocol)
    assert sample_batched.shape == (1, 2)
    assert sample_device_tree == {"w": sample_device_arr}
    assert sample_dtype == DType.float32
    assert sample_np_tree == [sample_arr]
    assert isinstance(sample_sharded, ShardingAttrProtocol) and sample_sharded.sharding is not None
    assert isinstance(sample_tree, dict) and "a" in sample_tree
    assert sample_num == 3.14
    assert sample_key == (0, 42)
    assert sample_scalar == 7
    assert sample_shape == (2, 3)

    assert ChexifyChecks.user == frozenset({"user"})
    assert ChexifyChecks.nan == frozenset({"nan"})
    assert ChexifyChecks.index == frozenset({"index"})
    assert ChexifyChecks.div == frozenset({"div"})
    assert ChexifyChecks.float == frozenset({"nan", "div"})
    assert ChexifyChecks.automatic == frozenset({"nan", "index", "div"})
    assert ChexifyChecks.all == frozenset({"user", "nan", "index", "div"})


def test_device_and_sharding_classes() -> None:
    """Test Device and PmapSharding implementations and protocols."""
    d_cpu = Device("cpu", 0)
    d_cpu_same = Device("cpu", 0)
    d_gpu = Device("gpu", 1)

    assert isinstance(d_cpu, DeviceProtocol)
    assert d_cpu.platform == "cpu"
    assert d_cpu.id == 0
    assert d_cpu == d_cpu_same
    assert d_cpu != d_gpu
    assert d_cpu != "not_a_device"
    assert hash(d_cpu) == hash(d_cpu_same)
    assert repr(d_cpu) == "Device(platform='cpu', id=0)"

    sharding_default = PmapSharding()
    assert isinstance(sharding_default, ShardingProtocol)
    assert sharding_default.device_set == frozenset({d_cpu})
    assert not sharding_default.is_fully_replicated

    sharding_custom = PmapSharding(devices=[d_cpu, d_gpu], is_fully_replicated=True)
    assert sharding_custom.device_set == frozenset({d_cpu, d_gpu})
    assert sharding_custom.is_fully_replicated

    # Verify Tier-0 DeviceType / Tier0Device / parse_device_spec / _coerce_device_item / _devices_match
    t0_cuda = Tier0Device(device_type=DeviceType.CUDA, index=1)
    d_from_cuda = Device.from_tier0_device(t0_cuda)
    assert d_from_cuda == Device("gpu", 1)
    d_unknown = Device("custom_sim", 0)
    assert d_unknown.to_tier0_device() is None
    assert d_unknown == Device("custom_sim", 0)
    assert d_unknown != d_cpu

    class _CustomDevProto:
        """Minimal DeviceProtocol implementation for non-Device branch testing."""

        @property
        def platform(self) -> str:
            """Return platform string."""
            return "custom_sim"

        @property
        def id(self) -> int:
            """Return device ordinal."""
            return 0

    proto_dev = _CustomDevProto()
    assert d_unknown == proto_dev
    assert (d_cpu == _CustomDevProto()) is False

    from zero_chex.devices import _coerce_device_item, _devices_match

    assert _coerce_device_item(t0_cuda) == Device("gpu", 1)
    assert _coerce_device_item(CompilerDevice("gpu", 2)) == Device("gpu", 2)
    assert _coerce_device_item(CompilerDevice("unknown_backend", 0)) == Device("unknown_backend", 0)
    assert _coerce_device_item("/device:TPU:3") == Device("tpu", 3)
    assert _coerce_device_item("Device(type='gpu', index=1 )") == Device("gpu", 1)
    assert _coerce_device_item("webgpu:0") == Device("cpu", 0)
    assert _devices_match(Device("gpu", 1), Device("gpu", 1)) is True
    assert _devices_match(d_unknown, proto_dev) is True
    parsed_spec = parse_device_spec("tpu:2")
    assert isinstance(parsed_spec, Ok) and parsed_spec.value.index == 2


def test_zero_array_methods_and_properties() -> None:
    """Test ZeroArray construction, nested sequences, shape validation, factories, and equality."""
    arr_scalar = ZeroArray(5.0)
    assert arr_scalar.shape == ()
    assert arr_scalar.ndim == 0
    assert arr_scalar.size == 1
    assert arr_scalar.dtype == DType.float32
    assert arr_scalar.sharding is None
    assert arr_scalar.devices() == (Device("cpu", 0),)
    assert arr_scalar.to_list() == [5.0]
    assert arr_scalar == 5.0
    assert arr_scalar != 6.0
    assert arr_scalar != "invalid"
    assert hash(arr_scalar) == hash(ZeroArray(5.0))
    assert is_scalar(arr_scalar)
    with pytest.raises(TypeError, match="unsized 0-D"):
        len(arr_scalar)

    arr_nested = ZeroArray([[1, 2, 3], [4, 5, 6]])
    assert arr_nested.shape == (2, 3)
    assert arr_nested.to_list() == [1, 2, 3, 4, 5, 6]

    with pytest.raises(ValueError, match="Ragged nested sequence"):
        ZeroArray([[1, 2], [3]])
    with pytest.raises(ValueError, match="cannot reshape array"):
        ZeroArray([1, 2, 3], shape=(2, 2))

    arr_empty_seq = ZeroArray([])
    assert arr_empty_seq.shape == (0,)
    assert arr_empty_seq.to_list() == []

    d_gpu = Device("gpu", 0)
    sharding = PmapSharding([d_gpu])
    arr_broadcast = ZeroArray(2.0, shape=(2, 3), device=d_gpu, sharding=sharding)
    assert arr_broadcast.shape == (2, 3)
    assert arr_broadcast.ndim == 2
    assert arr_broadcast.size == 6
    assert len(arr_broadcast) == 2
    assert list(arr_broadcast) == [2.0] * 6
    assert arr_broadcast.devices() == (d_gpu,)
    assert arr_broadcast.sharding is sharding

    arr_multi_dev = ZeroArray([1, 2], shape=(2,), dtype=DType.int32, device=[d_gpu])
    assert arr_multi_dev.devices() == (d_gpu,)
    assert "ZeroArray(" in repr(arr_multi_dev)

    arr_empty = ZeroArray([1.0], shape=(0,))
    assert arr_empty.to_list() == []
    assert arr_empty.size == 0

    z_float = ZeroArray.zeros((2, 2))
    z_int = ZeroArray.zeros(3, dtype=DType.int32)
    z_tshape = ZeroArray.zeros(TensorShape((2, 3)))
    o_float = ZeroArray.ones((2, 2))
    o_int = ZeroArray.ones(3, dtype=DType.int32)
    o_tshape = ZeroArray.ones(TensorShape((2, 3)))
    arr_from_tshape = ZeroArray([1.0, 2.0], shape=TensorShape((2,)))
    spec_f32 = TensorSpec(shape=(2, 2), dtype=DType.float32)
    arr_from_spec = ZeroArray.from_tensor_spec(spec_f32)
    assert z_tshape.shape == (2, 3)
    assert o_tshape.shape == (2, 3)
    assert arr_from_tshape.shape == (2,)
    assert arr_from_spec.shape == (2, 2)
    assert arr_from_spec.to_tensor_spec() == spec_f32
    assert ZeroArray(1, dtype="int32").to_tensor_spec().dtype == DType.int32
    assert ZeroArray(1, dtype=int).to_tensor_spec().dtype == DType.int32
    assert ZeroArray(True, dtype=bool).to_tensor_spec().dtype == DType.bool
    assert ZeroArray(1 + 2j, dtype=complex).to_tensor_spec().dtype == DType.complex64
    assert ZeroArray(1.0, dtype=float).to_tensor_spec().dtype == DType.float32

    class _ZeroDimTensorShapeHolder:
        """Helper exposing 0-D TensorShape on .shape."""

        @property
        def shape(self) -> TensorShape:
            """Return 0-D TensorShape."""
            return TensorShape(())

    class _ZeroDimTupleHolder:
        """Helper exposing () on .shape."""

        @property
        def shape(self) -> tuple[int, ...]:
            """Return () shape."""
            return ()

    assert is_scalar(TensorSpec(shape=(), dtype=DType.float32))
    assert not is_scalar(spec_f32)
    assert is_scalar(_ZeroDimTensorShapeHolder())
    assert is_scalar(_ZeroDimTupleHolder())
    assert z_float.to_list() == [0.0, 0.0, 0.0, 0.0]
    assert z_int.to_list() == [0, 0, 0]
    assert o_float.to_list() == [1.0, 1.0, 1.0, 1.0]
    assert o_int.to_list() == [1, 1, 1]
    assert z_int == ZeroArray([0, 0, 0], shape=(3,), dtype=DType.int32)
    assert isinstance(z_float, ArrayProtocol)
    assert is_array(z_float)
    assert not is_array(42)
    assert is_scalar(42)
    assert not is_scalar("not_a_scalar")
    assert not is_scalar(z_float)


def test_pytreedef_methods() -> None:
    """Test PyTreeDef structural properties, equality, hashing, and repr."""
    leaf = PyTreeDef()
    assert leaf.node_type == "leaf"
    assert leaf.keys == ()
    assert leaf.children == ()
    assert leaf.custom_cls is None
    assert leaf.num_leaves == 1
    assert repr(leaf) == "PyTreeDef(*)"

    node = PyTreeDef(node_type="dict", keys=("a", "b"), children=(leaf, leaf))
    node_same = PyTreeDef(node_type="dict", keys=("a", "b"), children=(leaf, leaf))
    assert node.num_leaves == 2
    assert node == node_same
    assert node != leaf
    assert node != "not_a_treedef"
    assert hash(node) == hash(node_same)
    assert "PyTreeDef(dict" in repr(node)

    from zero_chex._src import pytypes

    src_dev: pytypes.Device = pytypes.Device("tpu", 2)
    assert src_dev.platform == "tpu" and src_dev.id == 2
    src_def = pytypes.PyTreeDef(node_type="tuple", keys=(0,), children=(pytypes.PyTreeDef(),))
    assert src_def.num_leaves == 1
    src_arr: pytypes.ArrayNumpy = ZeroArray([1.0, 2.0])
    assert src_arr.shape == (2,)

    # Verify Tier-0 TreeDef, TREE_DEF_EQ, and PyTreeNodeTypeclass witness integration
    list_def = PyTreeDef(node_type="list", keys=(0,), children=(leaf,))
    tuple_key_def = PyTreeDef(node_type="custom", keys=(("nested", 0),), children=(leaf,))
    assert isinstance(node.to_tree_def(), TreeDef)
    assert isinstance(list_def.to_tree_def(), TreeDef)
    assert isinstance(tuple_key_def.to_tree_def(), TreeDef)
    assert node.matches_tree_def(node_same) is True
    assert TREE_DEF_EQ.eq(node.to_tree_def(), leaf.to_tree_def()) is False

    import dataclasses as std_dc

    from zero_chex._src.tree_util import get_registered_pytree_witness, register_custom_pytree_node
    from zero_chex.dataclasses import dataclass as chex_dataclass

    @chex_dataclass
    class _WitnessPoint:
        """Sample Chex dataclass verifying Tier-0 PyTreeNodeTypeclass witness registration."""

        x: int
        y: int

    pt = _WitnessPoint(x=3, y=4)
    witness = get_registered_pytree_witness(_WitnessPoint)
    assert isinstance(witness, PyTreeNodeTypeclass)
    flat_children, flat_aux = witness.flatten_fn(pt)
    rebuilt_pt = witness.unflatten_fn(flat_aux, flat_children)
    assert rebuilt_pt == pt

    @std_dc.dataclass
    class _BadUnflattenBox:
        """Dataclass testing defensive TypeError branch when unflatten returns a non-dataclass."""

        v: int

    register_custom_pytree_node(
        _BadUnflattenBox,
        lambda b: ((b.v,), ("v",)) if isinstance(b, _BadUnflattenBox) else ((), ()),
        lambda _keys, _vals: 123,
    )
    bad_witness = get_registered_pytree_witness(_BadUnflattenBox)
    assert bad_witness is not None
    with pytest.raises(TypeError, match="did not return a CustomDataclassInstance"):
        bad_witness.unflatten_fn(("v",), (1,))
