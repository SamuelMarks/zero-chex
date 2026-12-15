"""ml-switcheroo-compiler v0.0.5 FrontendDialectContract, CheckedIso, and Codec witnesses for zero-chex."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ml_switcheroo_compiler.contracts import (
    CheckedIso,
    DialectEqualityWitnesses,
    DialectLawSamples,
    FrontendDialectContract,
    FunctionalizedModule,
    PureForwardFn,
    RNGDisciplineWitness,
    SpatialLayout,
    StateParadigm,
    TensorTree,
    verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.core import EagerMode
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import (
    DType as CompilerDType,
)
from ml_switcheroo_compiler.core.dtype import (
    parse_dtype_result,
)
from ml_switcheroo_compiler.core.errors import (
    CompilerDomainError,
    InvariantViolationFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.ops import add as _compiler_add
from ml_switcheroo_compiler.ops import array as _compiler_array
from ml_switcheroo_compiler.ops import matmul as _compiler_matmul
from ml_switcheroo_ir import (
    Codec,
    CodecError,
    DType,
    Eq,
    Err,
    NonEmpty,
    Ok,
    Result,
    Validation,
)
from zero_jax.numpy import ndarray as JaxNdarray
from zero_jax.random.prng import split as _prng_split

from zero_chex.types import Device, DTypeLikeProtocol, ZeroArray

_CANONICAL_CHEX_DTYPE_MAP: dict[str, CompilerDType] = {
    "float64": CompilerDType.float64,
    "float32": CompilerDType.float32,
    "float16": CompilerDType.float16,
    "bfloat16": CompilerDType.bfloat16,
    "complex64": CompilerDType.complex64,
    "complex128": CompilerDType.complex128,
    "int64": CompilerDType.int64,
    "int32": CompilerDType.int32,
    "int16": CompilerDType.int16,
    "int8": CompilerDType.int8,
    "uint64": CompilerDType.uint64,
    "uint32": CompilerDType.uint32,
    "uint16": CompilerDType.uint16,
    "uint8": CompilerDType.uint8,
    "bool": CompilerDType.bool,
}

_SUPPORTED_CHEX_PLATFORMS: frozenset[str] = frozenset({"cpu", "gpu", "tpu"})


@dataclass(frozen=True, slots=True)
class PureChexAssertionModule:
    """Pure functional PyTree module representation witnessing ``StateParadigm.PURE_PYTREE``.

    Attributes:
        params: Immutable mapping of trainable parameter tensors.
        buffers: Immutable mapping of non-trainable state buffers.
        forward_fn: Pure forward transition function ``(params, buffers, inputs) -> Result[..., (out, new_buffers)]``.
    """

    params: dict[str, CompilerTensor]
    buffers: dict[str, CompilerTensor]
    forward_fn: PureForwardFn


def _resolve_zero_array_compiler_dtype(arr: ZeroArray) -> Result[CompilerDomainError, CompilerDType]:
    """Resolve a ``ZeroArray.dtype`` annotation into a validated ``CompilerDType``.

    Args:
        arr: Source ``ZeroArray`` instance.

    Returns:
        ``Ok(CompilerDType)`` if supported, else ``Err(InvariantViolationFault)``.
    """
    raw_dt = arr.dtype
    if isinstance(raw_dt, CompilerDType):
        cand_name = raw_dt.value
    elif isinstance(raw_dt, DType):
        cand_name = raw_dt.value
    elif isinstance(raw_dt, DTypeLikeProtocol):
        cand_name = raw_dt.name
    elif isinstance(raw_dt, type):
        if raw_dt is bool:
            cand_name = "bool"
        elif raw_dt is int:
            cand_name = "int32"
        elif raw_dt is complex:
            cand_name = "complex64"
        else:
            cand_name = "float32"
    else:
        cand_name = raw_dt
    parsed = parse_dtype_result(cand_name)
    if isinstance(parsed, Err) or parsed.value.value not in _CANONICAL_CHEX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_chex.tensor_iso",
                invariant="supported_numeric_dtype",
                context=f"Unsupported ZeroArray dtype for compiler tensor conversion: {raw_dt!r}",
            )
        )
    return Ok(_CANONICAL_CHEX_DTYPE_MAP[parsed.value.value])


def _zero_array_to_compiler_tensor(arr: ZeroArray) -> Result[CompilerDomainError, CompilerTensor]:
    """Lift a ``ZeroArray`` into a canonical ``ml_switcheroo_compiler.Tensor``.

    Args:
        arr: Frontend ``ZeroArray`` instance.

    Returns:
        ``Ok(CompilerTensor)`` or ``Err(InvariantViolationFault)``.
    """
    dt_res = _resolve_zero_array_compiler_dtype(arr)
    if isinstance(dt_res, Err):
        return dt_res
    with EagerMode():
        built = _compiler_array(arr.tolist(), dtype=dt_res.value)
    if built.shape != arr.shape:
        return Ok(arr.to_jax_array()._tensor)
    return Ok(built)


def _compiler_tensor_to_zero_array(tensor: CompilerTensor) -> Result[CompilerDomainError, ZeroArray]:
    """Project a canonical ``ml_switcheroo_compiler.Tensor`` into a ``ZeroArray``.

    Args:
        tensor: Compiler ``Tensor`` instance.

    Returns:
        ``Ok(ZeroArray)`` or ``Err(InvariantViolationFault)`` for non-numeric wire dtypes.
    """
    dt_val = tensor.dtype.value
    if dt_val not in _CANONICAL_CHEX_DTYPE_MAP:
        return Err(
            InvariantViolationFault(
                subsystem="zero_chex.tensor_iso",
                invariant="supported_compiler_tensor_dtype",
                context=f"Unsupported compiler Tensor dtype {dt_val!r} for ZeroArray projection",
            )
        )
    dev = Device(tensor.device.type, tensor.device.index)
    return Ok(ZeroArray(tensor, shape=tensor.shape, dtype=dt_val, device=dev))


ZERO_CHEX_ARRAY_ISO: CheckedIso[ZeroArray, CompilerTensor] = CheckedIso(
    to_target=_zero_array_to_compiler_tensor,
    from_target=_compiler_tensor_to_zero_array,
)


def _encode_chex_dtype(dtype_name: str) -> CompilerDType:
    """Encode a canonical ``zero_chex`` dtype string into ``CompilerDType``.

    Args:
        dtype_name: Canonical lowercase dtype name (e.g. ``"float32"``).

    Returns:
        Corresponding compiler ``DType`` enum member.
    """
    normalized = dtype_name.strip().lower().removeprefix("dtype.")
    return _CANONICAL_CHEX_DTYPE_MAP.get(normalized, CompilerDType.float32)


def _decode_chex_dtype(wire_dtype: CompilerDType) -> Result[CodecError, str]:
    """Decode a ``CompilerDType`` wire enum into a canonical ``zero_chex`` dtype string.

    Args:
        wire_dtype: Compiler ``DType`` enum value.

    Returns:
        ``Ok`` canonical dtype string or ``Err(CodecError)``.
    """
    if wire_dtype.value not in _CANONICAL_CHEX_DTYPE_MAP:
        return Err(
            CodecError(
                path=("dtype",),
                expected="supported Chex numeric DType",
                actual_description=str(wire_dtype.value),
                message=f"Unsupported Chex dtype {wire_dtype.value!r}",
            )
        )
    return Ok(str(wire_dtype.value))


ZERO_CHEX_DTYPE_CODEC: Codec[CompilerDType, str] = Codec(
    encode=_encode_chex_dtype,
    decode=_decode_chex_dtype,
)


def _encode_chex_device(dev: Device) -> CompilerDevice:
    """Encode a ``zero_chex.Device`` into a ``ml_switcheroo_compiler.core.device.Device``.

    Args:
        dev: Frontend ``zero_chex.Device`` instance.

    Returns:
        Canonical compiler ``Device``.
    """
    return CompilerDevice(dev.platform, dev.id)


def _decode_chex_device(wire_dev: CompilerDevice) -> Result[CodecError, Device]:
    """Decode a ``ml_switcheroo_compiler.core.device.Device`` into a ``zero_chex.Device``.

    Args:
        wire_dev: Compiler ``Device`` instance.

    Returns:
        ``Ok(Device)`` or ``Err(CodecError)`` if ordinal is negative or platform unsupported.
    """
    plat = wire_dev.type.strip().lower()
    if wire_dev.index < 0:
        return Err(
            CodecError(
                path=("device", "index"),
                expected="non-negative device ordinal",
                actual_description=str(wire_dev.index),
                message=f"Negative device ordinal {wire_dev.index}",
            )
        )
    if plat not in _SUPPORTED_CHEX_PLATFORMS:
        return Err(
            CodecError(
                path=("device", "platform"),
                expected="one of ('cpu', 'gpu', 'tpu')",
                actual_description=plat,
                message=f"Unsupported Chex device platform {plat!r}",
            )
        )
    return Ok(Device(platform=plat, id=wire_dev.index))


ZERO_CHEX_DEVICE_CODEC: Codec[CompilerDevice, Device] = Codec(
    encode=_encode_chex_device,
    decode=_decode_chex_device,
)


def _split_chex_prng_key(key: ZeroArray, num: int) -> Result[CompilerDomainError, tuple[ZeroArray, ...]]:
    """Deterministically split a ``zero_chex`` PRNG key ``ZeroArray`` of shape ``(2,)`` into ``num`` subkeys.

    Args:
        key: Frontend PRNG key ``ZeroArray`` of shape ``(2,)``.
        num: Positive number of subkeys to derive.

    Returns:
        ``Ok`` tuple of ``num`` subkey ``ZeroArray`` instances or ``Err``.
    """
    if num <= 0 or key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_chex.rng_discipline",
                invariant="valid_prng_split_request",
                context=f"Expected key.shape == (2,) and num >= 1, got shape={key.shape}, num={num}",
            )
        )
    seed_res = _zero_array_to_compiler_tensor(key)
    if isinstance(seed_res, Err):
        return seed_res
    split_arr = _prng_split(seed_res.value, num)
    if not isinstance(split_arr, JaxNdarray):
        return Err(
            InvariantViolationFault(
                subsystem="zero_chex.rng_discipline",
                invariant="split_returned_ndarray",
                context="PRNG split did not produce a JaxNdarray",
            )
        )
    subkeys = tuple(ZeroArray(split_arr[idx], shape=(2,), dtype="int32") for idx in range(num))
    return Ok(subkeys)


def _chex_prng_to_canonical_seed(key: ZeroArray) -> Result[CompilerDomainError, CompilerTensor]:
    """Convert a ``zero_chex`` PRNG key ``ZeroArray`` of shape ``(2,)`` into a canonical seed ``Tensor``.

    Args:
        key: Frontend PRNG key ``ZeroArray``.

    Returns:
        ``Ok`` canonical seed ``CompilerTensor`` or ``Err``.
    """
    if key.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_chex.rng_discipline",
                invariant="prng_key_shape_2",
                context=f"Expected PRNG key shape (2,), got {key.shape}",
            )
        )
    return _zero_array_to_compiler_tensor(key)


def _chex_prng_from_canonical_seed(seed_tensor: CompilerTensor) -> Result[CompilerDomainError, ZeroArray]:
    """Reconstruct a ``zero_chex`` PRNG key ``ZeroArray`` from a canonical seed ``Tensor`` of shape ``(2,)``.

    Args:
        seed_tensor: Canonical 2-element seed ``CompilerTensor``.

    Returns:
        ``Ok`` reconstructed PRNG key ``ZeroArray`` or ``Err``.
    """
    if seed_tensor.shape != (2,):
        return Err(
            InvariantViolationFault(
                subsystem="zero_chex.rng_discipline",
                invariant="canonical_seed_shape_2",
                context=f"Expected canonical seed shape (2,), got {seed_tensor.shape}",
            )
        )
    return _compiler_tensor_to_zero_array(seed_tensor)


ZERO_CHEX_RNG_WITNESS: RNGDisciplineWitness[ZeroArray] = RNGDisciplineWitness(
    split_key=_split_chex_prng_key,
    to_canonical_seed=_chex_prng_to_canonical_seed,
    from_canonical_seed=_chex_prng_from_canonical_seed,
)


def _extract_flat_tensor_dict(
    tree: TensorTree,
    subsystem: str,
) -> Result[CompilerDomainError, dict[str, CompilerTensor]]:
    """Validate and extract a flat ``dict[str, CompilerTensor]`` from a ``TensorTree`` mapping.

    Args:
        tree: Candidate ``TensorTree`` expected to be a string-keyed mapping of ``CompilerTensor`` leaves.
        subsystem: Diagnostic label for error reporting.

    Returns:
        ``Ok`` tensor dictionary or ``Err``.
    """
    if not isinstance(tree, Mapping):
        return Err(
            InvariantViolationFault(
                subsystem=subsystem,
                invariant="expected_mapping_tensor_tree",
                context=f"Expected Mapping[str, Tensor], got {type(tree).__name__}",
            )
        )
    extracted: dict[str, CompilerTensor] = {}
    for key, val in tree.items():
        if not isinstance(val, CompilerTensor):
            return Err(
                InvariantViolationFault(
                    subsystem=subsystem,
                    invariant="expected_tensor_leaf",
                    context=f"Key {key!r} did not hold a Tensor leaf",
                )
            )
        extracted[str(key)] = val
    return Ok(extracted)


def functionalize_chex_module(
    module: PureChexAssertionModule,
) -> Result[CompilerDomainError, FunctionalizedModule[PureChexAssertionModule]]:
    """Decompose a ``PureChexAssertionModule`` into a ``FunctionalizedModule`` witness record.

    Args:
        module: Pure PyTree assertion module instance.

    Returns:
        ``Ok`` functionalized module witness.
    """

    def _reconstruct(
        params_tree: TensorTree,
        buffers_tree: TensorTree,
    ) -> Result[CompilerDomainError, PureChexAssertionModule]:
        """Reconstruct ``PureChexAssertionModule`` from updated parameter and buffer trees.

        Args:
            params_tree: Reconstructed trainable parameter tree.
            buffers_tree: Reconstructed non-trainable buffer tree.

        Returns:
            ``Ok`` rebuilt module or ``Err``.
        """
        params_res = _extract_flat_tensor_dict(params_tree, "zero_chex.functionalize.params")
        if isinstance(params_res, Err):
            return params_res
        buffers_res = _extract_flat_tensor_dict(buffers_tree, "zero_chex.functionalize.buffers")
        if isinstance(buffers_res, Err):
            return buffers_res
        return Ok(
            PureChexAssertionModule(
                params=params_res.value,
                buffers=buffers_res.value,
                forward_fn=module.forward_fn,
            )
        )

    return Ok(
        FunctionalizedModule(
            trainable_params=dict(module.params),
            non_trainable_buffers=dict(module.buffers),
            pure_forward=module.forward_fn,
            reconstruct=_reconstruct,
        )
    )


def _compiler_tensors_equal(lhs: CompilerTensor, rhs: CompilerTensor) -> bool:
    """Compare two ``ml_switcheroo_compiler.Tensor`` instances by shape, dtype, and eager values.

    Args:
        lhs: First compiler tensor.
        rhs: Second compiler tensor.

    Returns:
        ``True`` when shape, dtype, and element values are identical.
    """
    return bool(
        lhs.shape == rhs.shape
        and lhs.dtype == rhs.dtype
        and lhs.to_backend_array().tolist() == rhs.to_backend_array().tolist()
    )


def _zero_arrays_equal(lhs: ZeroArray, rhs: ZeroArray) -> bool:
    """Compare two ``ZeroArray`` instances by shape, normalized dtype, and flat elements.

    Args:
        lhs: First ``ZeroArray``.
        rhs: Second ``ZeroArray``.

    Returns:
        ``True`` when shape, normalized dtype, and element values match.
    """
    lhs_dt = str(lhs.dtype.value if isinstance(lhs.dtype, (DType, CompilerDType)) else lhs.dtype).lower()
    rhs_dt = str(rhs.dtype.value if isinstance(rhs.dtype, (DType, CompilerDType)) else rhs.dtype).lower()
    return bool(lhs.shape == rhs.shape and lhs_dt == rhs_dt and lhs.to_list() == rhs.to_list())


ZERO_CHEX_FRONTEND_ARRAY_EQ: Eq[ZeroArray] = Eq(eq=_zero_arrays_equal)
COMPILER_TENSOR_VALUE_EQ: Eq[CompilerTensor] = Eq(eq=_compiler_tensors_equal)
ZERO_CHEX_DTYPE_STR_EQ: Eq[str] = Eq(eq=lambda a, b: a == b)
ZERO_CHEX_DEVICE_EQ: Eq[Device] = Eq(eq=lambda a, b: a.platform == b.platform and a.id == b.id)

ZERO_CHEX_EQUALITY_WITNESSES: DialectEqualityWitnesses[ZeroArray, str, Device, ZeroArray] = DialectEqualityWitnesses(
    frontend_tensor_eq=ZERO_CHEX_FRONTEND_ARRAY_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_VALUE_EQ,
    dtype_eq=ZERO_CHEX_DTYPE_STR_EQ,
    device_eq=ZERO_CHEX_DEVICE_EQ,
    rng_eq=ZERO_CHEX_FRONTEND_ARRAY_EQ,
)

ZERO_CHEX_DIALECT_CONTRACT: FrontendDialectContract[
    ZeroArray,
    str,
    Device,
    PureChexAssertionModule,
    ZeroArray,
] = FrontendDialectContract(
    dialect_name="zero_chex",
    spatial_layout=SpatialLayout.NHWC,
    state_paradigm=StateParadigm.PURE_PYTREE,
    tensor_iso=ZERO_CHEX_ARRAY_ISO,
    dtype_codec=ZERO_CHEX_DTYPE_CODEC,
    device_codec=ZERO_CHEX_DEVICE_CODEC,
    functionalize_module=functionalize_chex_module,
    rng_discipline=ZERO_CHEX_RNG_WITNESS,
)


def _linear_pure_forward(
    params: TensorTree,
    buffers: TensorTree,
    inputs: tuple[CompilerTensor, ...],
) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
    """Execute a pure affine forward pass ``x @ w + b`` for dialect law verification.

    Args:
        params: Mapping containing ``"w"`` and ``"b"`` parameter tensors.
        buffers: Mapping of non-trainable state buffers.
        inputs: Single-element input tensor tuple ``(x,)``.

    Returns:
        ``Ok((output, buffers))`` or ``Err``.
    """
    p_res = _extract_flat_tensor_dict(params, "zero_chex.sample_module.params")
    if isinstance(p_res, Err):
        return p_res
    if not inputs or "w" not in p_res.value or "b" not in p_res.value:
        return Err(
            InvariantViolationFault(
                subsystem="zero_chex.sample_module",
                invariant="valid_affine_inputs_and_params",
                context="Expected non-empty inputs and 'w'/'b' parameter tensors",
            )
        )
    prod = _compiler_matmul(inputs[0], p_res.value["w"])
    out = _compiler_add(prod, p_res.value["b"])
    if not isinstance(out, CompilerTensor):
        return Err(
            InvariantViolationFault(
                subsystem="zero_chex.sample_module",
                invariant="tensor_forward_output",
                context="Affine forward did not return a CompilerTensor",
            )
        )
    return Ok((out, buffers))


def build_default_chex_dialect_samples() -> DialectLawSamples[
    ZeroArray,
    str,
    Device,
    PureChexAssertionModule,
    ZeroArray,
]:
    """Construct canonical sample values covering all five ``FrontendDialectContract`` law axes.

    Returns:
        Sample suite for ``ZERO_CHEX_DIALECT_CONTRACT`` law verification.
    """
    ct_a = _compiler_array([[1.0, 2.0], [3.0, 4.0]], dtype=CompilerDType.float32)
    ct_b = _compiler_array([10, 20, 30], dtype=CompilerDType.int32)
    arr_a = ZeroArray([[1.0, 2.0], [3.0, 4.0]], shape=(2, 2), dtype="float32")
    arr_b = ZeroArray([10, 20, 30], shape=(3,), dtype="int32")
    w_ct = _compiler_array([[0.5, -1.0], [1.5, 2.0]], dtype=CompilerDType.float32)
    b_ct = _compiler_array([0.25, -0.25], dtype=CompilerDType.float32)
    step_ct = _compiler_array([1], dtype=CompilerDType.int32)
    key0 = ZeroArray([0, 0], shape=(2,), dtype="int32")
    key7 = ZeroArray([0, 7], shape=(2,), dtype="int32")
    sample_mod = PureChexAssertionModule(
        params={"w": w_ct, "b": b_ct},
        buffers={"step": step_ct},
        forward_fn=_linear_pure_forward,
    )
    return DialectLawSamples(
        frontend_tensors=(arr_a, arr_b),
        compiler_tensors=(ct_a, ct_b),
        frontend_dtypes=("float32", "float64", "int32", "bool"),
        compiler_dtypes=(
            CompilerDType.float32,
            CompilerDType.float64,
            CompilerDType.int32,
            CompilerDType.bool,
        ),
        frontend_devices=(Device("cpu", 0), Device("cpu", 1)),
        compiler_devices=(CompilerDevice("cpu", 0), CompilerDevice("cpu", 1)),
        sample_modules=(sample_mod,),
        sample_inputs=(ct_a,),
        sample_rngs=(key0, key7),
    )


def verify_zero_chex_dialect_contract() -> Validation[NonEmpty[CompilerDomainError], None]:
    """Verify that ``ZERO_CHEX_DIALECT_CONTRACT`` satisfies all ``FrontendDialectContract`` laws.

    Returns:
        ``Valid(None)`` when all isomorphism, codec, functionalization, and RNG laws hold.
    """
    return verify_frontend_dialect_laws(
        ZERO_CHEX_DIALECT_CONTRACT,
        ZERO_CHEX_EQUALITY_WITNESSES,
        build_default_chex_dialect_samples(),
    )


__all__ = [
    "COMPILER_TENSOR_VALUE_EQ",
    "PureChexAssertionModule",
    "ZERO_CHEX_ARRAY_ISO",
    "ZERO_CHEX_DEVICE_CODEC",
    "ZERO_CHEX_DEVICE_EQ",
    "ZERO_CHEX_DIALECT_CONTRACT",
    "ZERO_CHEX_DTYPE_CODEC",
    "ZERO_CHEX_DTYPE_STR_EQ",
    "ZERO_CHEX_EQUALITY_WITNESSES",
    "ZERO_CHEX_FRONTEND_ARRAY_EQ",
    "ZERO_CHEX_RNG_WITNESS",
    "build_default_chex_dialect_samples",
    "functionalize_chex_module",
    "verify_zero_chex_dialect_contract",
]
