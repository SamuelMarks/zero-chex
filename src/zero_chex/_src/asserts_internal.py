"""Internal assertion helpers, runtime state, error formatting, and path utilities for zero_chex."""

from __future__ import annotations

import contextlib
import functools
import math
import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, NoReturn, ParamSpec, TypeVar

import zero_jax
from ml_switcheroo_compiler import ops as _compiler_ops
from ml_switcheroo_compiler.backends.eager_registry import global_eager_registry
from ml_switcheroo_compiler.core import EagerMode
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.shape import OpValue, is_traced_data
from ml_switcheroo_compiler.core.tensor import ensure_tensor
from ml_switcheroo_compiler.interpreter.eager_ir import evaluate_eager_op_ir
from ml_switcheroo_compiler.tracing.state import global_tracing_state
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor
from ml_switcheroo_ir import (
    AttributeValue,
    DType,
    Err,
    LogicalNode,
    Ok,
    Result,
    SymInt,
    SymNode,
    TensorShape,
    TensorSpec,
)

from zero_chex._algebra.dialect import ZERO_CHEX_ARRAY_ISO
from zero_chex._algebra.errors import (
    DevicePlacementDomainFault,
    ZeroChexDomainError,
    format_chex_boundary_message,
    raise_chex_boundary,
)
from zero_chex._algebra.identifiers import (
    PlatformName,
    parse_platform_name,
    validate_positive_device_count,
)
from zero_chex.types import (
    ArrayDType,
    ArrayMetadataDescriptorProtocol,
    ArrayProtocol,
    CompilerTensor,
    DictKey,
    DTypeAttrProtocol,
    DTypeLikeProtocol,
    EllipsisType,
    JaxNdarray,
    MetadataArrayProtocol,
    NamedTuplePyTreeProtocol,
    NestedScalarSequence,
    NestedToListArrayProtocol,
    PyTree,
    Scalar,
    ShapeDim,
    ShapeOnlyProtocol,
    TDimMatcher,
    ToListProtocol,
    TShapeMatcher,
    VariableLeafProtocol,
    ZeroArray,
)

P = ParamSpec("P")
R = TypeVar("R")

ERR_PREFIX: str = "[Chex] Assertion"
DISABLE_ASSERTIONS: bool = False

VALID_DTYPE_NAMES: frozenset[str] = frozenset(
    {
        "bool",
        "bool_",
        "int",
        "int4",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint",
        "uint4",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float",
        "float16",
        "float32",
        "float64",
        "bfloat16",
        "complex",
        "complex64",
        "complex128",
        "str",
    }
)


class AssertionRuntimeState:
    """Thread-safe container for global assertion state, trace counters, and device configs."""

    def __init__(self) -> None:
        """Initialize the default assertion runtime state."""
        self.enabled: bool = True
        self.in_chexify_context: int = 0
        self.emit_traced_ir_assertions: bool = False
        self.lock: threading.Lock = threading.Lock()
        self.trace_counts: dict[str, int] = {}
        self.trace_seen_signatures: dict[str, set[str]] = {}
        self._next_fn_token: int = 0
        self.n_cpu_devices: int = 1
        self.n_gpu_devices: int = 1
        self.n_tpu_devices: int = 1
        self.allowed_backends: frozenset[str] | None = None
        self.forbidden_backends: frozenset[str] | None = None
        self.jit_disabled: bool = False
        self.pmap_disabled: bool = False
        self.fake_pmap_jit_result: bool = False
        self.fake_pmap_ignore_groups: bool = False
        self.fake_pmap_parallel_axis: bool = False
        self.pending_chexify_errors: list[AssertionError] = []
        self.pending_chexify_queues: list[list[AssertionError]] = []

    def allocate_fn_key(self, fn_name: str) -> str:
        """Allocate a collision-free trace key independent of garbage-collected object ids.

        Args:
            fn_name: Function name for diagnostics.

        Returns:
            Unique string key for tracking trace counts.
        """
        with self.lock:
            self._next_fn_token += 1
            return f"{fn_name}#{self._next_fn_token}"


RUNTIME_STATE = AssertionRuntimeState()
TRACE_COUNTER: dict[str, int] = RUNTIME_STATE.trace_counts


def are_asserts_enabled() -> bool:
    """Return whether Chex assertions are currently enabled globally.

    Returns:
        True if assertions are enabled, False if disabled via disable_asserts() or DISABLE_ASSERTIONS.
    """
    return RUNTIME_STATE.enabled and not DISABLE_ASSERTIONS


def disable_asserts() -> None:
    """Disable all Chex assertions globally and synchronize DISABLE_ASSERTIONS."""
    global DISABLE_ASSERTIONS
    DISABLE_ASSERTIONS = True
    RUNTIME_STATE.enabled = False


def enable_asserts() -> None:
    """Enable all Chex assertions globally and synchronize DISABLE_ASSERTIONS."""
    global DISABLE_ASSERTIONS
    DISABLE_ASSERTIONS = False
    RUNTIME_STATE.enabled = True


def clear_trace_counter() -> None:
    """Reset all recorded function trace counters, JAX caches, and pending chexify errors."""
    zero_jax.clear_caches()
    with RUNTIME_STATE.lock:
        RUNTIME_STATE.trace_counts.clear()
        RUNTIME_STATE.trace_seen_signatures.clear()
        for q in RUNTIME_STATE.pending_chexify_queues:
            q.clear()
        RUNTIME_STATE.pending_chexify_queues.clear()
        RUNTIME_STATE.pending_chexify_errors.clear()
        RUNTIME_STATE.jit_disabled = False
        RUNTIME_STATE.pmap_disabled = False
        RUNTIME_STATE.fake_pmap_jit_result = False
        RUNTIME_STATE.fake_pmap_ignore_groups = False
        RUNTIME_STATE.fake_pmap_parallel_axis = False
        RUNTIME_STATE.emit_traced_ir_assertions = False


def should_emit_traced_chex_ir() -> bool:
    """Return ``True`` when AoT tracing should emit ``domain='chex'`` diagnostic IR nodes.

    By default, AoT tracing evaluates structural rank/shape/dtype assertions purely at trace
    time without polluting ``LogicalGraph.nodes``; ``domain='chex'`` nodes are emitted only
    inside ``chexify(...)`` (``in_chexify_context > 0``) or ``traced_ir_assertions_scope(True)``.

    Returns:
        ``True`` if ``domain='chex'`` IR assertion nodes should be emitted during AoT tracing.
    """
    return RUNTIME_STATE.in_chexify_context > 0 or RUNTIME_STATE.emit_traced_ir_assertions


@contextlib.contextmanager
def traced_ir_assertions_scope(enabled: bool = True) -> Iterator[None]:
    """Context manager toggling explicit ``domain='chex'`` IR assertion node emission during AoT tracing.

    Args:
        enabled: Whether ``domain='chex'`` nodes should be emitted within this scope.

    Yields:
        None while ``RUNTIME_STATE.emit_traced_ir_assertions`` is set to ``enabled``.
    """
    prev = RUNTIME_STATE.emit_traced_ir_assertions
    RUNTIME_STATE.emit_traced_ir_assertions = enabled
    try:
        yield
    finally:
        RUNTIME_STATE.emit_traced_ir_assertions = prev


def set_n_cpu_devices(n: int | None = None) -> None:
    """Configure the number of simulated host CPU devices and synchronize with zero_jax.

    Args:
        n: Number of CPU devices to simulate (defaults to 1 if None).

    Raises:
        ValueError: If n is provided and is less than 1.
    """
    resolved = 1 if n is None else int(raise_chex_boundary(validate_positive_device_count(n)))
    RUNTIME_STATE.n_cpu_devices = resolved
    zero_jax.set_host_device_count(resolved)


def get_num_devices_available(platform: str) -> int:
    """Return the simulated number of available devices for a given platform.

    Args:
        platform: Hardware platform identifier ('cpu', 'gpu', or 'tpu').

    Returns:
        Number of simulated devices available on that platform.

    Raises:
        ValueError: If platform is not one of 'cpu', 'gpu', or 'tpu'.
    """
    parsed = str(raise_chex_boundary(parse_platform_name(platform, label="device type")))
    if parsed == "cpu":
        return RUNTIME_STATE.n_cpu_devices
    if parsed == "gpu":
        return RUNTIME_STATE.n_gpu_devices
    return RUNTIME_STATE.n_tpu_devices


def check_backend_permitted_result(
    backend: str | None,
    default_platform: str,
) -> Result[ZeroChexDomainError, PlatformName]:
    """Purely validate that a target backend/platform is permitted under active restrict_backends.

    Args:
        backend: Explicit backend name or None.
        default_platform: Fallback platform name if backend is None.

    Returns:
        ``Ok(PlatformName)`` when permitted, or ``Err(DevicePlacementDomainFault)``.
    """
    raw_target = backend if backend is not None else default_platform
    plat_res = parse_platform_name(raw_target, label="backend")
    if isinstance(plat_res, Err):
        return plat_res
    target = str(plat_res.value)
    if RUNTIME_STATE.forbidden_backends is not None and target in RUNTIME_STATE.forbidden_backends:
        return Err(DevicePlacementDomainFault(detail=f"Backend {target!r} is forbidden by restrict_backends."))
    if RUNTIME_STATE.allowed_backends is not None and target not in RUNTIME_STATE.allowed_backends:
        return Err(
            DevicePlacementDomainFault(
                detail=f"Backend {target!r} is not in allowed backends {RUNTIME_STATE.allowed_backends!r}."
            )
        )
    return Ok(plat_res.value)


def check_backend_permitted(backend: str | None, default_platform: str) -> None:
    """Validate that a target backend/platform is permitted under active restrict_backends.

    Args:
        backend: Explicit backend name or None.
        default_platform: Fallback platform name if backend is None.

    Raises:
        ValueError: If backend is not a recognized platform ('cpu', 'gpu', 'tpu').
        AssertionError: If the target backend is forbidden or excluded by restrict_backends.
    """
    raise_chex_boundary(check_backend_permitted_result(backend, default_platform))


def num_devices_available(devtype: str, backend: str | None = None) -> int:
    """Return the number of available devices matching devtype and optional backend.

    Args:
        devtype: Device platform name (e.g. 'cpu', 'gpu', 'tpu').
        backend: Optional backend filter name.

    Returns:
        Count of available matching devices.
    """
    if backend is not None:
        check_backend_permitted(backend, devtype)
    return get_num_devices_available(devtype)


def raise_chex_error(
    default_msg: str,
    *,
    custom_message: str | None = None,
    custom_message_format_vars: Sequence[Scalar | str] = (),
    include_default_message: bool = True,
    exception_type: type[Exception] = AssertionError,
) -> NoReturn:
    """Format and raise a Chex assertion error with optional custom message formatting.

    Args:
        default_msg: The standard diagnostic message generated by the assertion.
        custom_message: Optional user-supplied message or format string.
        custom_message_format_vars: Positional format arguments interpolated into custom_message.
        include_default_message: Whether to include default_msg alongside custom_message.
        exception_type: The Exception class to instantiate and raise.

    Raises:
        Exception: An instance of exception_type with the formatted message.
    """
    final_msg = format_chex_boundary_message(
        default_msg,
        custom_message=custom_message,
        custom_message_format_vars=custom_message_format_vars,
        include_default_message=include_default_message,
    )
    raise exception_type(final_msg)


class ChexAssertionWrapper(Generic[P, R]):
    """Typed callable wrapper for a Chex assertion function with optional jittable fallback."""

    def __init__(
        self,
        assert_fn: Callable[P, R],
        jittable_assert_fn: Callable[P, R] | None = None,
    ) -> None:
        """Initialize a ChexAssertionWrapper.

        Args:
            assert_fn: Primary host assertion callable.
            jittable_assert_fn: Optional jittable assertion callable for traced execution.
        """
        self._assert_fn = assert_fn
        self.jittable_assert_fn: Callable[P, R] | None = jittable_assert_fn
        self.__wrapped__ = assert_fn
        functools.update_wrapper(self, assert_fn)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R | None:
        """Execute the wrapped assertion if assertions are enabled.

        Args:
            *args: Positional arguments forwarded to the assertion function.
            **kwargs: Keyword arguments forwarded to the assertion function.

        Returns:
            The result of the assertion function if enabled, or None if disabled.
        """
        if not are_asserts_enabled():
            return None
        if RUNTIME_STATE.in_chexify_context > 0 and self.jittable_assert_fn is not None:
            return self.jittable_assert_fn(*args, **kwargs)
        return self._assert_fn(*args, **kwargs)


def chex_assertion(
    assert_fn: Callable[P, R],
    jittable_assert_fn: Callable[P, R] | None = None,
) -> ChexAssertionWrapper[P, R]:
    """Wrap a host assertion function with optional jittable assertion fallback.

    Args:
        assert_fn: Primary host assertion callable.
        jittable_assert_fn: Optional jittable assertion callable for traced execution.

    Returns:
        Wrapped assertion callable respecting are_asserts_enabled() and chexify context.
    """
    return ChexAssertionWrapper(assert_fn, jittable_assert_fn=jittable_assert_fn)


def format_shape_matcher(shape: TShapeMatcher) -> str:
    """Format a shape matcher sequence into a human-readable string representation.

    Args:
        shape: Sequence of dimension matchers (ints, sets, strings, ellipses, or None).

    Returns:
        Formatted string representation of the shape matcher.
    """
    parts: list[str] = []
    for d in shape:
        if isinstance(d, EllipsisType):
            parts.append("...")
        elif d is None:
            parts.append("*")
        else:
            parts.append(str(d))
    return f"({', '.join(parts)})"


def format_tree_path(path: tuple[DictKey, ...]) -> str:
    """Format a PyTree key path tuple into a slash-separated string representation.

    Args:
        path: Tuple of PyTree keys from root to leaf.

    Returns:
        Formatted path string.
    """
    return "/".join(str(p) for p in path) if path else "root"


def get_chexify_err_message(name: str, msg: str) -> str:
    """Construct a formatted chexify error message with assertion name and detail string.

    Args:
        name: Name of the chexified assertion function.
        msg: Error detail message.

    Returns:
        Formatted chexify error string.
    """
    return f"{ERR_PREFIX} {name} failed: {msg}"


def get_err_regex(message: str) -> str:
    """Return a regular expression pattern matching the provided error message.

    Args:
        message: The error message string.

    Returns:
        The escaped error message regex string.
    """
    return re.escape(message)


@dataclass(frozen=True, slots=True)
class TracedProxyInfo:
    """Metadata extracted from a traced ``ProxyTensor`` or proxy-backed tensor leaf.

    Attributes:
        proxy_id: SSA node identifier of the traced ``ProxyTensor`` in the active graph.
        shape: Symbolic or concrete dimension tuple carried by the traced tensor.
        dtype: Canonical element dtype string of the traced tensor.
    """

    proxy_id: str
    shape: tuple[ShapeDim, ...]
    dtype: str


def normalize_shape_dim(dim: ShapeDim) -> ShapeDim:
    """Normalize a concrete or symbolic dimension token, folding constant expressions to ``int``.

    Args:
        dim: Raw dimension entry (``int``, ``str``, ``SymInt``, or ``SymNode``).

    Returns:
        Concrete ``int`` if ``dim`` is statically constant, otherwise the symbolic token.
    """
    if isinstance(dim, int) and not isinstance(dim, bool):
        return dim
    if isinstance(dim, SymInt):
        return int(dim) if dim.is_constant else dim
    if isinstance(dim, SymNode):
        return dim.evaluate({}) if dim.is_constant else dim
    stripped = str(dim).strip()
    if stripped.isdigit():
        return int(stripped)
    return str(dim)


def is_valid_shape_dim(dim: ShapeDim) -> bool:
    """Check whether a dimension token is a valid non-negative integer or symbolic dimension.

    Args:
        dim: Candidate shape dimension token.

    Returns:
        True if ``dim`` is a non-boolean ``int >= 0``, symbolic node/wrapper, or non-empty ``str``.
    """
    if isinstance(dim, bool):
        return False
    if isinstance(dim, int):
        return dim >= 0
    if isinstance(dim, str):
        return bool(dim.strip())
    return True


def are_symbolic_dims_contradictory(lhs: ShapeDim, rhs: ShapeDim) -> bool:
    """Determine whether two symbolic/concrete dimension tokens are provably unequal for all bindings.

    Uses the ``ml-switcheroo-ir`` polynomial ring so affine contradictions such as ``B`` versus
    ``B + 1`` (whose difference is the non-zero constant ``-1``) are statically rejected, while
    unconstrained dynamic tokens such as ``"?"`` or ``("B", "N")`` remain runtime-unifiable.

    Args:
        lhs: Left dimension expression.
        rhs: Right dimension expression.

    Returns:
        True iff ``lhs - rhs`` reduces to a non-zero constant polynomial.
    """
    try:
        node_l = SymNode.to_node(lhs)
        node_r = SymNode.to_node(rhs)
    except (TypeError, ValueError):
        return False
    poly_l = node_l.to_polynomial()
    poly_r = node_r.to_polynomial()
    if poly_l is None or poly_r is None:
        return False
    diff = poly_l.sub(poly_r)
    return diff.is_const() and diff.get_const() != 0


def extract_traced_proxy(val: PyTree) -> TracedProxyInfo | None:
    """Extract ``TracedProxyInfo`` if ``val`` is a ``ProxyTensor`` or proxy-backed tensor/Variable.

    Args:
        val: Candidate PyTree leaf or tensor argument.

    Returns:
        ``TracedProxyInfo`` when ``val`` wraps a traced ``ProxyTensor``, otherwise ``None``.
    """
    if isinstance(val, VariableLeafProtocol):
        return extract_traced_proxy(val.value)
    if isinstance(val, ProxyTensor):
        return TracedProxyInfo(
            proxy_id=str(val.id),
            shape=tuple(normalize_shape_dim(d) for d in val.shape),
            dtype=str(val.dtype),
        )
    if isinstance(val, CompilerTensor) and is_traced_data(val.data):
        return TracedProxyInfo(
            proxy_id=str(val.data.id),
            shape=tuple(normalize_shape_dim(d) for d in val.shape),
            dtype=str(val.dtype.value),
        )
    if isinstance(val, JaxNdarray) and is_traced_data(val._tensor.data):
        return TracedProxyInfo(
            proxy_id=str(val._tensor.data.id),
            shape=tuple(normalize_shape_dim(d) for d in val._tensor.shape),
            dtype=str(val._tensor.dtype.value),
        )
    return None


def is_traced_leaf(val: PyTree) -> bool:
    """Return True if ``val`` is a traced ``ProxyTensor`` or proxy-backed tensor/Variable leaf.

    Args:
        val: Candidate PyTree leaf.

    Returns:
        True when ``val`` carries a traced ``ProxyTensor`` payload.
    """
    return extract_traced_proxy(val) is not None


def inspect_traced_proxy_non_finite_literal(proxy: TracedProxyInfo) -> str | None:
    """Inspect ``active_graph.nodes`` for any attached literal ``NaN`` or ``Inf`` constant on ``proxy``.

    Allows ``assert_tree_all_finite`` outside ``chexify`` to reject traced ``Constant`` or
    ``ConstantOfShape`` nodes carrying literal ``NaN``/``Inf`` attributes at trace time without
    emitting ungrounded ``domain='chex'`` nodes into production forward graphs.

    Args:
        proxy: Extracted ``TracedProxyInfo`` referencing an SSA node or input ID.

    Returns:
        Formatted ``repr(...)`` of the offending non-finite scalar if found, else ``None``.
    """
    active_graph = global_tracing_state.active_graph
    if active_graph is None or proxy.proxy_id not in active_graph.nodes:
        return None
    raw_val = active_graph.nodes[proxy.proxy_id].attributes.get("value")
    if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
        return None if math.isfinite(float(raw_val)) else repr(raw_val)
    if isinstance(raw_val, (list, tuple)):
        for elem in raw_val:
            if isinstance(elem, (int, float)) and not isinstance(elem, bool) and not math.isfinite(float(elem)):
                return repr(elem)
    return None


def emit_chex_ir_assertion(
    op_type: str,
    proxies: Sequence[TracedProxyInfo],
    attributes: Mapping[str, AttributeValue] | None = None,
) -> str | None:
    """Emit a side-effecting ``LogicalNode`` in the ``"chex"`` domain into the active ``LogicalGraph``.

    Never mutates ``active_graph.inputs`` or ``active_graph.input_specs`` (skipping ungrounded
    pre-session proxies not declared in ``active_graph.inputs`` or ``active_graph.nodes``), and
    respects the Wave-1 ``chex_ops.json`` maximum arity of 16 inputs per node.

    Args:
        op_type: Canonical ``chex`` operator name (``"AssertAllFinite"``, ``"AssertRank"``,
            ``"AssertShape"``, or ``"AssertEqualShape"``).
        proxies: Non-empty sequence of traced ``TracedProxyInfo`` operands.
        attributes: Optional JSON-safe IR attribute dictionary.

    Returns:
        The last emitted node identifier when tracing is active and grounded proxies exist, else ``None``.
    """
    if not global_tracing_state.is_tracing or global_tracing_state.active_graph is None or not proxies:
        return None
    active_graph = global_tracing_state.active_graph
    grounded = [p for p in proxies if p.proxy_id in active_graph.nodes or p.proxy_id in active_graph.inputs]
    if not grounded:
        return None

    attr_dict: dict[str, AttributeValue] = dict(attributes) if attributes is not None else {}
    last_node_id: str | None = None
    step = 15 if len(grounded) > 16 else 16
    start = 0
    while start < len(grounded):
        chunk = grounded[start : start + 16]
        seq_idx = len(active_graph.nodes)
        node_id = f"chex_{op_type.lower()}_{seq_idx}"
        while node_id in active_graph.nodes:
            seq_idx += 1
            node_id = f"chex_{op_type.lower()}_{seq_idx}"
        node = LogicalNode(
            id=node_id,
            op_type=op_type,
            domain="chex",
            inputs=[p.proxy_id for p in chunk],
            outputs=[node_id],
            attributes=dict(attr_dict),
            shape_metadata=chunk[0].shape,
        )
        global_tracing_state.add_node(node)
        last_node_id = node_id
        start += step
    return last_node_id


def try_leaf_to_eager_compiler_tensor(leaf: PyTree) -> CompilerTensor | None:
    """Lift an eager ``CompilerTensor``, ``JaxNdarray``, or numeric ``ZeroArray`` into ``CompilerTensor``.

    Never materializes traced ``ProxyTensor`` leaves and returns ``None`` while ``global_tracing_state``
    is actively tracing.

    Args:
        leaf: Candidate PyTree leaf.

    Returns:
        Eager ``CompilerTensor`` ready for ``ml_switcheroo_compiler.ops``, or ``None``.
    """
    if isinstance(leaf, VariableLeafProtocol):
        return try_leaf_to_eager_compiler_tensor(leaf.value)
    if global_tracing_state.is_tracing or is_traced_leaf(leaf):
        return None
    if isinstance(leaf, CompilerTensor):
        return leaf
    if isinstance(leaf, JaxNdarray):
        return leaf._tensor
    if isinstance(leaf, ZeroArray):
        iso_res = ZERO_CHEX_ARRAY_ISO.to_target(leaf)
        if isinstance(iso_res, Ok):
            return iso_res.value
    return None


def dispatch_chex_ir_assertion(
    op_type: str,
    items: Sequence[PyTree],
    attributes: Mapping[str, AttributeValue] | None = None,
) -> str | None:
    """Emit a ``chex`` IR assertion node during AoT tracing or evaluate a proven eager ``chex`` IR step.

    When ``items`` contains traced ``ProxyTensor`` operands inside an active ``TracerSession``, emits
    a side-effecting ``LogicalNode`` in the ``"chex"`` domain. Otherwise, when eager tensor operands
    are present outside tracing, lowers the assertion through ``evaluate_eager_op_ir`` so eager
    assertions mint ``ProvenGraph[AcyclicAndSchemaPhase]`` witnesses and increment
    ``get_eager_ir_step_count()``.

    Args:
        op_type: Canonical ``chex`` operator name (``"AssertAllFinite"``, ``"AssertRank"``,
            ``"AssertShape"``, or ``"AssertEqualShape"``).
        items: Sequence of PyTree leaves or tensor arguments.
        attributes: Optional JSON-safe IR attribute dictionary.

    Returns:
        Emitted IR node ID when tracing is active and ``items`` contains traced proxies, else ``None``.
    """
    proxies = [proxy for item in items if (proxy := extract_traced_proxy(item)) is not None]
    if proxies:
        if should_emit_traced_chex_ir():
            return emit_chex_ir_assertion(op_type, proxies, attributes=attributes)
        return None
    if global_tracing_state.is_tracing:
        return None
    eager_tensors = [ct for item in items if (ct := try_leaf_to_eager_compiler_tensor(item)) is not None]
    if not eager_tensors:
        return None
    if op_type == "AssertEqualShape" and len(eager_tensors) < 2:
        return None
    kw_attrs: dict[str, OpValue] = dict(attributes) if attributes is not None else {}
    step = 15 if len(eager_tensors) > 16 else 16
    start = 0
    while start < len(eager_tensors):
        chunk = tuple(eager_tensors[start : start + 16])
        evaluate_eager_op_ir(op_type, chunk, kw_attrs)
        start += step
    return None


def eager_tensor_all_finite(tensor: CompilerTensor) -> bool:
    """Evaluate elementwise finiteness of an eager ``CompilerTensor`` via ``ml_switcheroo_compiler.ops``.

    Routes ``isfinite`` and ``all`` through ``evaluate_eager_op_ir`` (minting proven
    ``ml-switcheroo-ir`` single-op graphs) and extracts only the final scalar boolean verdict.

    Args:
        tensor: Concrete eager ``CompilerTensor`` operand.

    Returns:
        ``True`` if every element in ``tensor`` is finite, ``False`` otherwise.
    """
    with EagerMode():
        finite_mask = _compiler_ops.isfinite(tensor)
        verdict = _compiler_ops.all(finite_mask)
        return bool(verdict)


_PROMOTE_TO_FLOAT_DTYPES: frozenset[str] = frozenset({"bool", "uint4", "uint8", "uint16", "uint32", "uint64"})


def eager_tensors_all_close(
    lhs: CompilerTensor,
    rhs: CompilerTensor,
    *,
    rtol: float,
    atol: float,
    equal_nan: bool,
) -> bool:
    """Evaluate elementwise numerical closeness of two eager ``CompilerTensor``s via compiler ops.

    Routes ``isfinite``, ``abs``, ``subtract``, ``less_equal``, and ``all`` through
    ``ml_switcheroo_compiler.ops`` (``evaluate_eager_op_ir`` -> ``ml-switcheroo-ir``) before
    extracting only the final scalar boolean verdict.

    Args:
        lhs: Left concrete eager ``CompilerTensor``.
        rhs: Right concrete eager ``CompilerTensor``.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        equal_nan: Whether matching ``NaN`` positions are treated as equal.

    Returns:
        ``True`` if ``lhs`` and ``rhs`` have identical shapes and all elements are close within tolerance.
    """
    if lhs.shape != rhs.shape:
        return False
    with EagerMode():
        af = _compiler_ops.add(lhs, 0.0) if lhs.dtype.value in _PROMOTE_TO_FLOAT_DTYPES else lhs
        bf = _compiler_ops.add(rhs, 0.0) if rhs.dtype.value in _PROMOTE_TO_FLOAT_DTYPES else rhs
        both_fin = _compiler_ops.logical_and(_compiler_ops.isfinite(af), _compiler_ops.isfinite(bf))
        if bool(_compiler_ops.all(both_fin)):
            diff = _compiler_ops.abs(_compiler_ops.subtract(af, bf))
            tol = _compiler_ops.add(atol, _compiler_ops.multiply(rtol, _compiler_ops.abs(bf)))
            return bool(_compiler_ops.all(_compiler_ops.less_equal(diff, tol)))

        safe_a = _compiler_ops.nan_to_num(af, nan=0.0, posinf=0.0, neginf=0.0)
        safe_b = _compiler_ops.nan_to_num(bf, nan=0.0, posinf=0.0, neginf=0.0)
        diff = _compiler_ops.abs(_compiler_ops.subtract(safe_a, safe_b))
        tol = _compiler_ops.add(atol, _compiler_ops.multiply(rtol, _compiler_ops.abs(safe_b)))
        fin_ok = _compiler_ops.logical_and(both_fin, _compiler_ops.less_equal(diff, tol))
        same_inf = _compiler_ops.logical_and(
            _compiler_ops.logical_and(_compiler_ops.isinf(af), _compiler_ops.isinf(bf)),
            _compiler_ops.equal(af, bf),
        )
        elem_ok = _compiler_ops.logical_or(fin_ok, same_inf)
        if equal_nan:
            both_nan = _compiler_ops.logical_and(_compiler_ops.isnan(af), _compiler_ops.isnan(bf))
            elem_ok = _compiler_ops.logical_or(elem_ok, both_nan)
        return bool(_compiler_ops.all(elem_ok))


def _flatten_nested_scalars(data: NestedScalarSequence | Scalar) -> list[Scalar]:
    """Recursively flatten a scalar or nested sequence of scalars into a flat list.

    Args:
        data: Scalar or nested sequence of scalars.

    Returns:
        Flat list of scalars.
    """
    if isinstance(data, (int, float, complex, bool)):
        return [data]
    flat_items: list[Scalar] = []
    for elem in data:
        flat_items.extend(_flatten_nested_scalars(elem))
    return flat_items


def extract_flat_scalars(leaf: PyTree) -> list[Scalar]:
    """Extract a flat list of scalar values from an eager leaf array, Variable, or scalar.

    Never materializes or calls ``.to_backend_array()`` / ``.tolist()`` on traced ``ProxyTensor`` leaves.

    Args:
        leaf: Array, Variable, or scalar leaf value.

    Returns:
        Flat list of numeric scalars (empty for traced ``ProxyTensor`` or non-numeric leaves).
    """
    if isinstance(leaf, VariableLeafProtocol):
        return extract_flat_scalars(leaf.value)
    if is_traced_leaf(leaf):
        return []
    if isinstance(leaf, CompilerTensor):
        raw_ct: NestedScalarSequence | Scalar = leaf.to_backend_array().tolist()
        return _flatten_nested_scalars(raw_ct)
    if isinstance(leaf, ToListProtocol):
        return list(leaf.to_list())
    if isinstance(leaf, JaxNdarray):
        raw_jax: NestedScalarSequence | Scalar = leaf._tensor.to_backend_array().tolist()
        return _flatten_nested_scalars(raw_jax)
    if isinstance(leaf, NestedToListArrayProtocol):
        return _flatten_nested_scalars(leaf.tolist())
    if isinstance(leaf, (int, float, complex, bool)):
        return [leaf]
    return []


def has_valid_shape_tuple(val: ShapeOnlyProtocol) -> bool:
    """Check whether a ShapeOnlyProtocol object has a valid concrete or symbolic shape tuple.

    Args:
        val: Candidate object exposing ``.shape``.

    Returns:
        True if ``val.shape`` is a ``TensorShape`` or a tuple of valid concrete/symbolic dimensions.
    """
    raw_shape = val.shape
    if isinstance(raw_shape, TensorShape):
        return True
    return all(is_valid_shape_dim(d) for d in raw_shape)


def get_leaf_shape(x: PyTree) -> tuple[ShapeDim, ...]:
    """Extract the concrete or symbolic shape tuple of a scalar, array, proxy, TensorSpec, or sequence.

    Args:
        x: The value whose shape should be determined.

    Returns:
        A tuple of concrete ``int`` or symbolic (``str``, ``SymInt``, ``SymNode``) dimensions.

    Raises:
        AssertionError: If a nested sequence has ragged sub-shapes.
    """
    if isinstance(x, VariableLeafProtocol):
        return get_leaf_shape(x.value)
    if isinstance(x, ProxyTensor):
        return tuple(normalize_shape_dim(d) for d in x.shape)
    if isinstance(x, CompilerTensor):
        return tuple(normalize_shape_dim(d) for d in x.shape)
    if isinstance(x, JaxNdarray):
        return tuple(normalize_shape_dim(d) for d in x._tensor.shape)
    if isinstance(x, MetadataArrayProtocol) and isinstance(x.metadata, ArrayMetadataDescriptorProtocol):
        return tuple(normalize_shape_dim(d) for d in x.metadata.shape)
    if isinstance(x, TensorSpec):
        return tuple(normalize_shape_dim(d) for d in x.shape)
    if isinstance(x, LogicalNode):
        return tuple(normalize_shape_dim(d) for d in x.shape_metadata) if x.shape_metadata is not None else ()
    if isinstance(x, (ArrayProtocol, NestedToListArrayProtocol, ArrayMetadataDescriptorProtocol)):
        return tuple(normalize_shape_dim(d) for d in x.shape)
    if isinstance(x, ShapeOnlyProtocol) and has_valid_shape_tuple(x):
        raw_s = x.shape
        dims_seq: Sequence[ShapeDim] = raw_s.dims if isinstance(raw_s, TensorShape) else raw_s
        return tuple(normalize_shape_dim(d) for d in dims_seq)
    if isinstance(x, (list, tuple)) and not isinstance(x, NamedTuplePyTreeProtocol):
        if not x:
            return (0,)
        first_sub = get_leaf_shape(x[0])
        for elem in x[1:]:
            if get_leaf_shape(elem) != first_sub:
                raise AssertionError(f"Ragged sequence has inconsistent sub-shapes: {[get_leaf_shape(e) for e in x]}")
        return (len(x),) + first_sub
    return ()


def get_concrete_leaf_shape(x: PyTree) -> tuple[int, ...]:
    """Extract a strictly concrete integer shape tuple from ``x``.

    Args:
        x: Value with concrete integer dimensions.

    Returns:
        Tuple of non-boolean integer dimension sizes.

    Raises:
        ValueError: If ``x`` carries any unresolved symbolic dimension.
    """
    raw = get_leaf_shape(x)
    concrete: list[int] = []
    for dim in raw:
        if not isinstance(dim, int) or isinstance(dim, bool):
            raise ValueError(f"Expected concrete integer dimensions, got symbolic shape {raw!r}.")
        concrete.append(dim)
    return tuple(concrete)


def get_leaf_size(x: PyTree) -> int:
    """Extract the total element count of a concrete scalar, array, Variable, or nested sequence.

    Args:
        x: The value whose size should be determined.

    Returns:
        Total number of elements.
    """
    return math.prod(get_concrete_leaf_shape(x))


def _runtime_chex_assert_all_finite(
    backend_module: PyTree,
    *args: PyTree,
    **kwargs: AttributeValue,
) -> PyTree:
    """Runtime interpreter handler for ``chex::AssertAllFinite`` nodes during graph execution.

    Args:
        backend_module: Active backend module supplied by ``EagerOpRegistry``.
        *args: Evaluated input tensor or scalar operands.
        **kwargs: Unused node attributes.

    Returns:
        The first input operand unchanged when all operands are finite.

    Raises:
        AssertionError: If assertions are enabled and any operand contains ``NaN`` or ``Inf``.
    """
    _ = (backend_module, kwargs)
    if are_asserts_enabled():
        for operand in args:
            ct = ensure_tensor(operand)
            if not eager_tensor_all_finite(ct):
                raise AssertionError("Tree contains non-finite value during chex::AssertAllFinite execution.")
    return args[0] if args else None


def _runtime_chex_assert_rank(
    backend_module: PyTree,
    *args: PyTree,
    **kwargs: AttributeValue,
) -> PyTree:
    """Runtime interpreter handler for ``chex::AssertRank`` nodes during graph execution.

    Args:
        backend_module: Active backend module supplied by ``EagerOpRegistry``.
        *args: Evaluated input tensor operand(s).
        **kwargs: Node attributes containing optional ``expected_ranks``.

    Returns:
        The first input operand unchanged when rank matches ``expected_ranks``.

    Raises:
        AssertionError: If assertions are enabled and runtime operand rank mismatches ``expected_ranks``.
    """
    _ = backend_module
    if are_asserts_enabled() and args:
        expected = kwargs.get("expected_ranks")
        ct = ensure_tensor(args[0])
        actual_rank = len(ct.shape)
        if isinstance(expected, int) and not isinstance(expected, bool) and actual_rank != expected:
            raise AssertionError(f"Expected rank {expected}, got {actual_rank}.")
        if isinstance(expected, (list, tuple)) and actual_rank not in expected:
            raise AssertionError(f"Expected rank in {expected!r}, got {actual_rank}.")
    return args[0] if args else None


def _runtime_dim_matches_attr(
    actual_dim: int,
    token: AttributeValue,
    bindings: dict[str, int],
) -> bool:
    """Match a concrete runtime integer dimension against a serialized ``AssertShape`` attribute token.

    Args:
        actual_dim: Concrete runtime axis dimension.
        token: Serialized matcher token (``int``, ``"*"``, ``None``, list of candidate ints, or symbol string).
        bindings: Mutable symbolic dimension bindings dictionary.

    Returns:
        True if ``actual_dim`` satisfies ``token``.
    """
    if token is None or token == "*":
        return True
    if isinstance(token, int) and not isinstance(token, bool):
        return actual_dim == token
    if isinstance(token, (list, tuple)):
        return actual_dim in token
    if isinstance(token, str):
        if token in bindings:
            return bindings[token] == actual_dim
        bindings[token] = actual_dim
        return True
    return False


def _runtime_chex_assert_shape(
    backend_module: PyTree,
    *args: PyTree,
    **kwargs: AttributeValue,
) -> PyTree:
    """Runtime interpreter handler for ``chex::AssertShape`` nodes during graph execution.

    Args:
        backend_module: Active backend module supplied by ``EagerOpRegistry``.
        *args: Evaluated input tensor operand(s).
        **kwargs: Node attributes containing optional ``expected_shapes``.

    Returns:
        The first input operand unchanged when runtime shape matches ``expected_shapes``.

    Raises:
        AssertionError: If assertions are enabled and runtime operand shape mismatches ``expected_shapes``.
    """
    _ = backend_module
    if are_asserts_enabled() and args:
        expected = kwargs.get("expected_shapes")
        if isinstance(expected, (list, tuple)):
            ct = ensure_tensor(args[0])
            actual = tuple(int(d) for d in ct.shape)
            bindings: dict[str, int] = {}
            if "..." in expected:
                ell_idx = list(expected).index("...")
                prefix = expected[:ell_idx]
                suffix = expected[ell_idx + 1 :]
                if len(actual) < len(prefix) + len(suffix):
                    raise AssertionError(f"Shape {actual} is shorter than expected pattern {expected!r}.")
                for a_dim, tok in zip(actual[: len(prefix)], prefix, strict=False):
                    if not _runtime_dim_matches_attr(a_dim, tok, bindings):
                        raise AssertionError(f"Shape {actual} prefix does not match {expected!r}.")
                if suffix:
                    for a_dim, tok in zip(actual[-len(suffix) :], suffix, strict=False):
                        if not _runtime_dim_matches_attr(a_dim, tok, bindings):
                            raise AssertionError(f"Shape {actual} suffix does not match {expected!r}.")
            else:
                if len(actual) != len(expected):
                    raise AssertionError(f"Shape {actual} rank does not match expected {expected!r}.")
                for a_dim, tok in zip(actual, expected, strict=False):
                    if not _runtime_dim_matches_attr(a_dim, tok, bindings):
                        raise AssertionError(f"Shape {actual} does not match expected {expected!r}.")
    return args[0] if args else None


def _runtime_chex_assert_equal_shape(
    backend_module: PyTree,
    *args: PyTree,
    **kwargs: AttributeValue,
) -> PyTree:
    """Runtime interpreter handler for ``chex::AssertEqualShape`` nodes during graph execution.

    Args:
        backend_module: Active backend module supplied by ``EagerOpRegistry``.
        *args: Evaluated input tensor operands.
        **kwargs: Node attributes containing optional ``dims`` list of integer axes.

    Returns:
        The first input operand unchanged when all operand shapes (or ``dims``) match.

    Raises:
        AssertionError: If assertions are enabled and operand shapes differ at runtime.
    """
    _ = backend_module
    if are_asserts_enabled() and len(args) >= 2:
        shapes = [tuple(int(d) for d in ensure_tensor(a).shape) for a in args]
        dims_attr = kwargs.get("dims")
        if isinstance(dims_attr, (list, tuple)):
            axes = [int(d) for d in dims_attr if isinstance(d, int) and not isinstance(d, bool)]
            ref = [shapes[0][ax] for ax in axes]
            for sh in shapes[1:]:
                if any(ax >= len(sh) or ax < -len(sh) for ax in axes) or [sh[ax] for ax in axes] != ref:
                    raise AssertionError(f"Arrays have different shapes along dims {axes}: {shapes}.")
        else:
            for sh in shapes[1:]:
                if sh != shapes[0]:
                    raise AssertionError(f"Arrays have different shapes: {shapes}.")
    return args[0] if args else None


def _register_chex_interpreter_ops() -> None:
    """Register runtime execution handlers for ``chex::Assert*`` IR operators on ``global_eager_registry``."""
    global_eager_registry.register("AssertAllFinite")(_runtime_chex_assert_all_finite)
    global_eager_registry.register("AssertRank")(_runtime_chex_assert_rank)
    global_eager_registry.register("AssertShape")(_runtime_chex_assert_shape)
    global_eager_registry.register("AssertEqualShape")(_runtime_chex_assert_equal_shape)


_register_chex_interpreter_ops()


def normalize_dtype_str(dt: ArrayDType) -> str:
    """Normalize a dtype specification or Python type to a canonical lowercase string.

    Args:
        dt: A DType enum, CompilerDType, DTypeLikeProtocol, Python type, or string name.

    Returns:
        Canonical dtype name string (e.g., 'float32', 'int', 'bool').

    Raises:
        ValueError: If dt is an unrecognized DTypeLikeProtocol name.
    """
    if isinstance(dt, (DType, CompilerDType)):
        return str(dt.value).lower()
    if isinstance(dt, DTypeLikeProtocol):
        cand = dt.name.lower()
        if cand.startswith("dtype."):
            cand = cand.split(".", 1)[1]
        if cand not in VALID_DTYPE_NAMES:
            raise ValueError(f"Unrecognized dtype name: {dt.name!r}")
        return "bool" if cand == "bool_" else cand
    if isinstance(dt, type):
        if dt is bool:
            return "bool"
        if dt is int:
            return "int"
        if dt is float:
            return "float"
        if dt is complex:
            return "complex"
        return dt.__name__.lower()
    raw = str(dt).lower()
    if raw.startswith("dtype."):
        raw = raw.split(".", 1)[1]
    return "bool" if raw == "bool_" else raw


def get_leaf_type(x: PyTree) -> ArrayDType:
    """Extract the dtype or Python scalar type of an input value.

    Args:
        x: Scalar, array, Variable, or sequence to inspect.

    Returns:
        The extracted ArrayDType.
    """
    if isinstance(x, VariableLeafProtocol):
        return get_leaf_type(x.value)
    if isinstance(x, MetadataArrayProtocol) and isinstance(x.metadata, ArrayMetadataDescriptorProtocol):
        return x.metadata.dtype
    if isinstance(x, TensorSpec):
        return x.dtype
    if isinstance(x, (ArrayProtocol, NestedToListArrayProtocol, DTypeAttrProtocol)):
        return x.dtype
    if isinstance(x, (int, float, complex, bool)):
        return type(x)
    return str(type(x).__name__)


_FLOAT_CATEGORY_DTYPES: frozenset[str] = frozenset({"float", "float16", "float32", "float64", "bfloat16"})
_INT_CATEGORY_DTYPES: frozenset[str] = frozenset({"int", "int4", "int8", "int16", "int32", "int64"})
_UINT_CATEGORY_DTYPES: frozenset[str] = frozenset({"uint", "uint4", "uint8", "uint16", "uint32", "uint64"})
_COMPLEX_CATEGORY_DTYPES: frozenset[str] = frozenset({"complex", "complex64", "complex128"})
_BOOL_CATEGORY_DTYPES: frozenset[str] = frozenset({"bool", "bool_"})


def dtypes_match(actual: ArrayDType, expected: ArrayDType) -> bool:
    """Compare an actual dtype and an expected dtype or Python scalar type category.

    Args:
        actual: Actual dtype extracted from an input value.
        expected: Expected dtype or Python type category.

    Returns:
        True if actual matches expected (including broad category matching like int32 -> int or bfloat16 -> float).
    """
    norm_a = normalize_dtype_str(actual)
    norm_e = normalize_dtype_str(expected)
    if norm_a == norm_e:
        return True
    for category, members in (
        ("float", _FLOAT_CATEGORY_DTYPES),
        ("int", _INT_CATEGORY_DTYPES),
        ("uint", _UINT_CATEGORY_DTYPES),
        ("complex", _COMPLEX_CATEGORY_DTYPES),
        ("bool", _BOOL_CATEGORY_DTYPES),
    ):
        if (norm_e == category and norm_a in members) or (norm_a == category and norm_e in members):
            return True
    return False


__all__ = [
    "AssertionRuntimeState",
    "ChexAssertionWrapper",
    "DISABLE_ASSERTIONS",
    "ERR_PREFIX",
    "RUNTIME_STATE",
    "TDimMatcher",
    "TRACE_COUNTER",
    "TShapeMatcher",
    "TracedProxyInfo",
    "VALID_DTYPE_NAMES",
    "are_asserts_enabled",
    "are_symbolic_dims_contradictory",
    "check_backend_permitted",
    "check_backend_permitted_result",
    "chex_assertion",
    "clear_trace_counter",
    "disable_asserts",
    "dispatch_chex_ir_assertion",
    "dtypes_match",
    "eager_tensor_all_finite",
    "eager_tensors_all_close",
    "emit_chex_ir_assertion",
    "enable_asserts",
    "extract_flat_scalars",
    "extract_traced_proxy",
    "format_shape_matcher",
    "format_tree_path",
    "get_chexify_err_message",
    "get_concrete_leaf_shape",
    "get_err_regex",
    "get_leaf_shape",
    "get_leaf_size",
    "get_leaf_type",
    "get_num_devices_available",
    "has_valid_shape_tuple",
    "inspect_traced_proxy_non_finite_literal",
    "is_traced_leaf",
    "is_valid_shape_dim",
    "normalize_dtype_str",
    "normalize_shape_dim",
    "num_devices_available",
    "raise_chex_error",
    "set_n_cpu_devices",
    "should_emit_traced_chex_ir",
    "traced_ir_assertions_scope",
    "try_leaf_to_eager_compiler_tensor",
]
