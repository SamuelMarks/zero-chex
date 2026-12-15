"""Tests for Dimensions, ChexVariantType, TestCase, @variants, and @all_variants."""

from __future__ import annotations

import pytest
import zero_jax.numpy as jnp

from zero_chex import (
    ChexVariantType,
    Device,
    Dimensions,
    TestCase,
    all_variants,
    restrict_backends,
    variants,
)
from zero_chex.types import ZeroArray
from zero_chex.utils import _DimLetterDescriptor
from zero_chex.variants import VariantDecorator, _select_variant_types


def test_chex_variant_type_enum() -> None:
    """Test ChexVariantType enum values, __str__, and _select_variant_types."""
    assert str(ChexVariantType.WITH_JIT) == "_with_jit"
    assert str(ChexVariantType.WITHOUT_JIT) == "_without_jit"
    assert str(ChexVariantType.WITH_DEVICE) == "_with_device"
    assert str(ChexVariantType.WITHOUT_DEVICE) == "_without_device"
    assert str(ChexVariantType.WITH_PMAP) == "_with_pmap"
    assert str(ChexVariantType.WITHOUT_PMAP) == "_without_pmap"

    selected = _select_variant_types(
        with_jit=False,
        without_jit=False,
        with_device=False,
        without_device=False,
        with_pmap=False,
        without_pmap=True,
    )
    assert selected == (ChexVariantType.WITHOUT_PMAP,)


def test_dimensions_comprehensive() -> None:
    """Test Dimensions initialization, indexing, assignment, deletion, descriptors, and error paths."""
    assert isinstance(Dimensions.B, _DimLetterDescriptor)
    dims = Dimensions({"A": 3}, B=2, T=4, N=8)
    assert dims["ABTN"] == (3, 2, 4, 8)
    assert dims["BTN"] == (2, 4, 8)
    assert dims["(BT)N"] == (8, 8)
    assert dims["B12"] == (2, 12)
    assert dims["B*N"] == (2, None, 8)
    assert dims.B == 2
    assert len(dims) == 4
    assert list(dims) == ["A", "B", "T", "N"]
    assert dims.size("BTN") == 64

    dims["__M"] = (2, 3, 4)
    assert dims.M == 24
    dims["__P"] = 7
    assert dims.P == 7
    with pytest.raises(ValueError, match="Cannot multiply None"):
        dims["__Q"] = (2, None)

    dims["X*12"] = (5, 99, 12)
    assert dims.X == 5
    dims.X = 5
    dims.X = None

    dims.K = None
    with pytest.raises(ValueError, match="Cannot multiply None"):
        _ = dims["(BK)"]
    with pytest.raises(ValueError, match="Invalid size"):
        dims.size("BK")

    del dims["N"]
    del dims.T
    with pytest.raises(KeyError):
        del dims["UNKNOWN"]
    with pytest.raises(AttributeError):
        del dims.Z
    with pytest.raises(AttributeError):
        _ = dims.Z

    with pytest.raises(TypeError, match="Dimension must be int or None"):
        dims._validate_dim(True)
    with pytest.raises(ValueError, match="Dimension must be > 0"):
        dims._validate_dim(0)
    with pytest.raises(TypeError, match="single-char string"):
        dims._validate_key("AB")
    with pytest.raises(TypeError, match="Key must be a string"):
        _ = dims[123]
    with pytest.raises(TypeError, match="Key must be a string"):
        dims[123] = 4
    with pytest.raises(ValueError, match=r"Unmatched '\('"):
        _ = dims["(B"]
    with pytest.raises(ValueError, match=r"Nested '\('"):
        _ = dims["((B))"]
    with pytest.raises(ValueError, match=r"Empty '\(\)'"):
        _ = dims["()"]
    with pytest.raises(ValueError, match=r"Unmatched '\)'"):
        _ = dims["B)"]
    with pytest.raises(KeyError):
        _ = dims["Z"]
    with pytest.raises(TypeError, match="Invalid dimension value type"):
        dims["Q"] = True
    with pytest.raises(ValueError, match="same length"):
        dims["AB"] = (1, 2, 3)
    with pytest.raises(ValueError, match="digit literal"):
        dims["12"] = 3
    with pytest.raises(ValueError, match="Conflicting assignment"):
        dims["B"] = 99


def test_variants_and_testcase() -> None:
    """Test TestCase, @variants, and @all_variants across single and multi-variant executions."""

    def _inc1(x: int) -> int:
        """Increment x by 1.

        Args:
            x: Input integer.

        Returns:
            x + 1.
        """
        return x + 1

    def _inc2(x: int) -> int:
        """Increment x by 2.

        Args:
            x: Input integer.

        Returns:
            x + 2.
        """
        return x + 2

    base_case = TestCase()
    with pytest.raises(RuntimeError, match="self.variant is not defined"):
        base_case.variant(_inc1)

    class SampleTest(TestCase):
        """Sample TestCase subclass exercising variant decorators."""

        def __init__(self) -> None:
            """Initialize SampleTest with a log of executed variant types."""
            super().__init__()
            self.seen_variants: list[ChexVariantType] = []

        @variants(with_jit=True)
        def run_jit(self) -> int:
            """Run with_jit variant."""
            fn = self.variant(_inc1)
            fn_kw = self.variant(static_argnums=0, static_argnames="extra")(_inc2)
            assert self._active_variant is not None
            assert self._active_variant.type == ChexVariantType.WITH_JIT
            res = fn(1) + fn(1) + fn_kw(1) - fn(1)
            assert self._active_variant.call_count == 4
            return res

        @variants(without_jit=True)
        def run_without_jit(self) -> int:
            """Run without_jit variant."""
            assert self._active_variant is not None
            assert self._active_variant.type == ChexVariantType.WITHOUT_JIT
            fn = self.variant(_inc1)
            return fn(0)

        @variants(with_device=True)
        def run_with_device(self) -> int:
            """Run with_device variant with ZeroArray and JaxNdarray device placement."""
            assert self._active_variant is not None
            assert self._active_variant.type == ChexVariantType.WITH_DEVICE

            def _dev_fn(arr: ZeroArray, j_arr: jnp.ndarray, scale: int = 1) -> int:
                """Verify device placement and return scalar sum.

                Args:
                    arr: Placed ZeroArray argument.
                    j_arr: Placed JaxNdarray argument.
                    scale: Integer scale factor.

                Returns:
                    Integer sum of first element and scale.
                """
                assert arr.devices() == (Device("cpu", 0),)
                assert j_arr.shape == (1,)
                first_elem = arr.to_list()[0]
                assert isinstance(first_elem, (int, float))
                return int(first_elem) + scale

            fn = self.variant(_dev_fn, device=Device("cpu", 0))
            fn_str = self.variant(_dev_fn, device="cpu:0")
            fn_backend = self.variant(_dev_fn, backend="cpu")
            j1 = jnp.array([1.0])
            assert isinstance(j1, jnp.ndarray)
            _ = fn_str(ZeroArray([1.0]), j1, scale=1)
            _ = fn_backend(ZeroArray([1.0]), j1, scale=1)
            return fn(ZeroArray([1.0]), j1, scale=1)

        @variants(without_device=True)
        def run_without_device(self) -> int:
            """Run without_device variant."""
            assert self._active_variant is not None
            assert self._active_variant.type == ChexVariantType.WITHOUT_DEVICE
            return 3

        @variants(with_pmap=True)
        def run_with_pmap(self) -> int:
            """Run with_pmap variant."""
            assert self._active_variant is not None
            assert self._active_variant.type == ChexVariantType.WITH_PMAP
            fn = self.variant(_inc1, axis_name="batch")
            _ = fn(3)
            return fn(3)

        @variants()
        def run_default(self) -> int:
            """Run default variant when all flags are False."""
            assert self._active_variant is not None
            assert self._active_variant.type == ChexVariantType.WITHOUT_PMAP
            return 5

        @variants
        def run_bare_variants(self) -> int:
            """Run bare @variants decorator."""
            return 6

        @all_variants
        def run_bare_all_variants(self) -> int:
            """Run bare @all_variants decorator and record each executed variant."""
            assert self._active_variant is not None
            self.seen_variants.append(self._active_variant.type)
            return len(self.seen_variants)

        @all_variants(with_pmap=False)
        def run_kw_all_variants(self) -> int:
            """Run parameterized @all_variants decorator."""
            assert self._active_variant is not None
            self.seen_variants.append(self._active_variant.type)
            return 8

        @variants(with_jit=True, without_jit=True)
        def run_parameterized(self, a: int, b: int = 10) -> int:
            """Run parameterized method across variants.

            Args:
                a: First integer parameter.
                b: Second integer parameter.

            Returns:
                a + b.
            """
            fn = self.variant(_inc1)
            return fn(a) + b

    inst = SampleTest()
    assert inst.run_jit() == 5
    assert inst.run_without_jit() == 1
    assert inst.run_with_device() == 2
    assert inst.run_without_device() == 3
    assert inst.run_with_pmap() == 4
    assert inst.run_default() == 5
    assert inst.run_bare_variants() == 6

    inst.seen_variants.clear()
    assert inst.run_bare_all_variants() == 5
    assert inst.seen_variants == [
        ChexVariantType.WITH_JIT,
        ChexVariantType.WITHOUT_JIT,
        ChexVariantType.WITH_DEVICE,
        ChexVariantType.WITHOUT_DEVICE,
        ChexVariantType.WITH_PMAP,
    ]
    assert SampleTest.run_bare_all_variants.variant_types == (
        ChexVariantType.WITH_JIT,
        ChexVariantType.WITHOUT_JIT,
        ChexVariantType.WITH_DEVICE,
        ChexVariantType.WITHOUT_DEVICE,
        ChexVariantType.WITH_PMAP,
    )

    inst.seen_variants.clear()
    assert inst.run_kw_all_variants() == 8
    assert len(inst.seen_variants) == 4
    assert inst.run_parameterized(5, b=20) == 26
    assert SampleTest.run_jit(inst) == 5

    with restrict_backends(forbidden=["cpu"]):
        with pytest.raises(AssertionError, match="forbidden by restrict_backends"):
            inst.run_with_device()

    with restrict_backends(allowed=["gpu"]):
        with pytest.raises(AssertionError, match="not in allowed backends"):
            inst.run_with_pmap()

    class PlainClass:
        """Plain non-TestCase class implementing VariantAttributeHolderProtocol."""

        def __init__(self) -> None:
            """Initialize plain class."""
            self.variant: VariantDecorator | None = None

        @variants(with_jit=True, without_jit=True)
        def run(self) -> int:
            """Execute method across two variants with existing self.variant attribute."""
            assert self.variant is not None
            return 10

    class PlainClassNoAttr:
        """Plain class without initial variant attribute."""

        @variants(with_jit=True, without_jit=True)
        def run(self) -> int:
            """Execute method without existing self.variant attribute."""
            return 11

    p1 = PlainClass()
    sentinel = VariantDecorator(ChexVariantType.WITHOUT_PMAP)
    p1.variant = sentinel
    assert p1.run() == 10
    assert PlainClass.run(p1) == 10
    assert p1.variant is sentinel

    p2 = PlainClassNoAttr()
    assert p2.run() == 11
    assert PlainClassNoAttr.run(p2) == 11

    @variants(with_jit=True, without_jit=True)
    def standalone() -> int:
        """Standalone zero-arg function wrapped with @variants."""
        return 12

    assert standalone() == 12
    assert standalone.executed_variants == [
        ChexVariantType.WITH_JIT,
        ChexVariantType.WITHOUT_JIT,
    ]

    assert TestCase.VARIANTS_MAIN_TEST_FN_NAME == "__variants_main_test_fn"
    assert Dimensions._HAS_DYNAMIC_ATTRIBUTES is True

    from zero_chex._src.variants import check_variant_arguments, count_num_calls

    wrapped_fn, get_calls = count_num_calls(_inc1)
    assert get_calls() == 0
    assert wrapped_fn(10) == 11
    assert wrapped_fn(20) == 21
    assert get_calls() == 2

    check_variant_arguments(with_jit=True, without_jit=False)
    with pytest.raises(ValueError, match="Unknown variant argument"):
        check_variant_arguments(invalid_flag=True)
    with pytest.raises(TypeError, match="must be a bool"):
        variants(with_jit=1)

    # Structural @variants test with StateMappingProtocol, VariableLeafProtocol, and NamedTuplePyTreeProtocol
    from collections.abc import Iterable, Iterator, Mapping
    from typing import NamedTuple

    from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
    from ml_switcheroo_compiler.core.tensor import ensure_tensor

    from zero_chex.types import DictKey, PyTree, VariableLeafProtocol

    class _VarStub:
        """Structural VariableLeafProtocol stub for @variants device placement."""

        def __init__(self, value: PyTree) -> None:
            """Initialize variable stub.

            Args:
                value: Inner PyTree leaf value.
            """
            self._value = value

        @property
        def value(self) -> PyTree:
            """Return inner value."""
            return self._value

        def copy(self) -> VariableLeafProtocol:
            """Return shallow copy."""
            return _VarStub(self._value)

        def replace(self, value: PyTree | None = None) -> VariableLeafProtocol:
            """Return updated variable stub.

            Args:
                value: Optional replacement value.

            Returns:
                New _VarStub instance.
            """
            return _VarStub(self._value if value is None else value)

    class _StateMapStub:
        """Structural StateMappingProtocol stub for @variants PyTree traversal."""

        def __init__(self, mapping: Mapping[str, PyTree] | None = None) -> None:
            """Initialize state mapping stub.

            Args:
                mapping: Optional key-to-PyTree dictionary.
            """
            self._data: dict[str, PyTree] = dict(mapping) if mapping is not None else {}

        def keys(self) -> Iterable[DictKey]:
            """Return mapping keys."""
            return tuple(self._data.keys())

        def __getitem__(self, key: DictKey) -> PyTree:
            """Lookup child PyTree by key.

            Args:
                key: Mapping key.

            Returns:
                Child PyTree.
            """
            return self._data[str(key)]

        def __len__(self) -> int:
            """Return mapping entry count."""
            return len(self._data)

        def __iter__(self) -> Iterator[DictKey]:
            """Iterate over mapping keys."""
            return iter(tuple(self._data.keys()))

    class _OptTupleStub(NamedTuple):
        """NamedTuplePyTreeProtocol container for @variants traversal."""

        step: CompilerTensor
        mu: dict[str, jnp.ndarray]

    class EcosystemVariantTest(TestCase):
        """TestCase verifying @variants with StateMappingProtocol, VariableLeafProtocol, and NamedTuple."""

        @variants(with_jit=True, without_jit=True, with_pmap=True, with_device=True)
        def run_ecosystem(self) -> jnp.ndarray:
            """Execute affine forward and structural state transfer across all 4 variants."""
            w_arr = jnp.array([[0.5, -0.5], [1.0, 0.25]])
            step_ct = ensure_tensor(1)
            mu_arr = jnp.array([1.0, 2.0])
            assert isinstance(w_arr, jnp.ndarray)
            assert isinstance(mu_arr, jnp.ndarray)
            state = _StateMapStub({"kernel": _VarStub(w_arr)})
            opt_state = _OptTupleStub(step=step_ct, mu={"w": mu_arr})

            def _linear_fn(x: jnp.ndarray) -> jnp.ndarray:
                """Compute affine product x @ w_arr.

                Args:
                    x: Input JaxNdarray.

                Returns:
                    Output JaxNdarray.
                """
                res = jnp.matmul(x, w_arr)
                assert isinstance(res, jnp.ndarray)
                return res

            def _step(
                x: jnp.ndarray,
                st: _StateMapStub,
                ost: _OptTupleStub,
            ) -> tuple[jnp.ndarray, _StateMapStub, _OptTupleStub]:
                """Run affine forward and return structural state and NamedTuple state.

                Args:
                    x: Input JaxNdarray.
                    st: Structural state mapping.
                    ost: Structural NamedTuple state.

                Returns:
                    Tuple of (output, state, opt_state).
                """
                return _linear_fn(x), st, ost

            x_in = jnp.array([[1.0, 2.0]])
            assert isinstance(x_in, jnp.ndarray)
            wrapped_mod = self.variant(_linear_fn)
            _ = wrapped_mod(x_in)
            wrapped_step = self.variant(_step)
            out, _, _ = wrapped_step(x_in, state, opt_state)
            return out

    eco_case = EcosystemVariantTest()
    eco_out = eco_case.run_ecosystem()
    assert eco_out.shape == (1, 2)

    from unittest.mock import patch

    from zero_chex.dataclasses import MappableDataclassMixin, _register_dataclass_pytree
    from zero_chex.variants import _invoke_placed_target

    class _PlainMappableSub(MappableDataclassMixin):
        """Non-dataclass subclass of MappableDataclassMixin testing defensive TypeError guards."""

    with pytest.raises(TypeError, match="is not a dataclass"):
        _PlainMappableSub._make(())
    with pytest.raises(TypeError, match="is not a dataclass instance"):
        MappableDataclassMixin.replace(42)
    with pytest.raises(TypeError, match="is not a registrable dataclass"):
        _register_dataclass_pytree(int)

    def _dummy_target(x: int) -> int:
        """Identity helper for _invoke_placed_target guard test.

        Args:
            x: Input integer.

        Returns:
            Unchanged integer.
        """
        return x

    with (
        patch("zero_chex.variants._is_device_placed_target", return_value=False),
        pytest.raises(TypeError, match="Expected callable variant target"),
    ):
        _invoke_placed_target(_dummy_target, (1,), {})
