"""Exhaustive unit and branch coverage tests for zero-chex's Haskell-inspired algebraic typing spine."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from ml_switcheroo_compiler.core.device import Device as CompilerDevice
from ml_switcheroo_compiler.core.dtype import DType as CompilerDType
from ml_switcheroo_compiler.core.errors import InvariantViolationFault
from ml_switcheroo_compiler.core.tensor import Tensor as CompilerTensor
from ml_switcheroo_compiler.core.tensor import TensorConfig
from ml_switcheroo_ir import (
    DType,
    Err,
    IdentifierKind,
    IdentifierParseError,
    Invalid,
    LogicalGraph,
    LogicalNode,
    NonEmpty,
    Ok,
    Ordering,
    Valid,
)
from ml_switcheroo_ir.validation.core import ValidationError, ValidationLevel

import zero_chex._algebra as alg
import zero_chex._algebra.dialect as dialect_mod
from zero_chex import ChexifyChecks, Device, PyTreeDef
from zero_chex.types import ZeroArray


class _NamedDTypeStub:
    """Helper class satisfying ``DTypeLikeProtocol`` via a ``.name`` property."""

    def __init__(self, dtype_name: str) -> None:
        """Initialize stub with ``dtype_name``.

        Args:
            dtype_name: Canonical dtype name string.
        """
        self._name = dtype_name

    @property
    def name(self) -> str:
        """Return canonical dtype name string."""
        return self._name


def test_closed_zero_chex_domain_error_adt_and_boundary_projection() -> None:
    """Exercise all 13 ZeroChexDomainError variants, catamorphism, Eq/Pretty witnesses, and boundary projection."""
    ir_err = IdentifierParseError(kind=IdentifierKind.NODE_ID, raw_value="", reason="empty")
    comp_err = InvariantViolationFault(subsystem="chex", invariant="inv", context="ctx")

    f_ir = alg.IrUpstreamDomainFault(error=ir_err)
    f_comp = alg.CompilerUpstreamDomainFault(error=comp_err)
    f_scalar = alg.ScalarDomainFault(actual_repr="'bad'", constraint="The argument 'bad' must be a scalar.")
    f_shape = alg.ShapeRankDomainFault(
        actual_shape=(2, 3),
        expected_pattern="(4, 3)",
        operation="Shape (2, 3) does not match expected pattern (4, 3).",
    )
    f_axis_oob = alg.AxisDimensionDomainFault(axis=3, ndim=2, actual_dim=None, expected_desc="")
    f_axis_cmp = alg.AxisDimensionDomainFault(axis=0, ndim=2, actual_dim=2, expected_desc="equal to 4")
    f_axis_plain = alg.AxisDimensionDomainFault(axis=0, ndim=2, actual_dim=2, expected_desc="")
    f_dtype_root = alg.DTypeMismatchDomainFault(actual_dtype="int32", expected_dtype="float32", path="root")
    f_dtype_path = alg.DTypeMismatchDomainFault(actual_dtype="int32", expected_dtype="float32", path="a/0")
    f_tree_struct = alg.PyTreeStructureDomainFault(
        expected_treedef="PyTreeDef(*)",
        actual_treedef="PyTreeDef(list)",
        context="assert_trees_all_equal_structs",
    )
    f_tree_leaf_root = alg.PyTreeLeafDomainFault(path="root", detail="Tree is None.")
    f_tree_leaf_path = alg.PyTreeLeafDomainFault(path="w/0", detail="Leaves are not equal")
    f_dev_assert = alg.DevicePlacementDomainFault(detail="No GPU devices available.", is_unknown_platform=False)
    f_dev_unknown = alg.DevicePlacementDomainFault(detail="Unknown backend: quantum", is_unknown_platform=True)
    f_grad_mismatch = alg.NumericalGradDomainFault(
        arg_index=0,
        elem_index=1,
        analytical=4.0,
        numerical=2.0,
        atol=0.01,
    )
    f_grad_detail = alg.NumericalGradDomainFault(
        arg_index=0,
        elem_index=0,
        analytical=0.0,
        numerical=0.0,
        atol=-1.0,
        detail="Tolerance atol must be non-negative, got -1.0.",
    )
    f_trace = alg.TraceCountDomainFault(max_traces=2, actual_traces=3)
    f_chexify = alg.ChexifyBatchDomainFault(
        categories=ChexifyChecks.all,
        messages=NonEmpty(head="nan check failed", tail=("div check failed",)),
    )
    f_batch = alg.BatchZeroChexFault(errors=NonEmpty(head=f_scalar, tail=(f_shape,)))

    all_faults: tuple[alg.ZeroChexDomainError, ...] = (
        f_ir,
        f_comp,
        f_scalar,
        f_shape,
        f_axis_oob,
        f_axis_cmp,
        f_axis_plain,
        f_dtype_root,
        f_dtype_path,
        f_tree_struct,
        f_tree_leaf_root,
        f_tree_leaf_path,
        f_dev_assert,
        f_dev_unknown,
        f_grad_mismatch,
        f_grad_detail,
        f_trace,
        f_chexify,
        f_batch,
    )

    for fault in all_faults:
        rendered = alg.ZERO_CHEX_ERROR_PRETTY.render(fault)
        assert len(rendered) > 5
        assert alg.ZERO_CHEX_ERROR_EQ.eq(fault, fault) is True

    assert alg.ZERO_CHEX_ERROR_EQ.eq(f_scalar, f_shape) is False
    assert "out of bounds" in alg.format_zero_chex_error(f_axis_oob)
    assert "(equal to 4)" in alg.format_zero_chex_error(f_axis_cmp)
    assert "dimension on axis 0" in alg.format_zero_chex_error(f_axis_plain)
    assert "Expected type float32, got int32." in alg.format_zero_chex_error(f_dtype_root)
    assert "at a/0" in alg.format_zero_chex_error(f_dtype_path)
    assert alg.format_zero_chex_error(f_tree_leaf_root) == "Tree is None."
    assert alg.format_zero_chex_error(f_tree_leaf_path) == "Error at w/0: Leaves are not equal"
    assert "Gradient mismatch at arg 0[1]" in alg.format_zero_chex_error(f_grad_mismatch)
    assert "Tolerance atol" in alg.format_zero_chex_error(f_grad_detail)

    assert isinstance(alg.to_chex_exception(f_dev_unknown), ValueError)
    assert isinstance(alg.to_chex_exception(f_dev_assert), AssertionError)
    assert isinstance(alg.to_chex_exception(f_batch, exception_type=RuntimeError), RuntimeError)

    msg_default = alg.format_chex_boundary_message("base msg")
    msg_with_custom = alg.format_chex_boundary_message(
        "base msg",
        custom_message="bad {}",
        custom_message_format_vars=(7,),
        include_default_message=True,
    )
    msg_only_custom = alg.format_chex_boundary_message(
        "base msg",
        custom_message="custom only",
        include_default_message=False,
    )
    assert msg_default == "base msg"
    assert msg_with_custom == "base msg [bad 7]"
    assert msg_only_custom == "[Chex] Assertion failed: custom only"

    assert alg.raise_chex_boundary(Ok(99)) == 99
    with pytest.raises(AssertionError, match="must be a scalar"):
        alg.raise_chex_boundary(Err(f_scalar))

    assert alg.raise_chex_validation_boundary(Valid("ok_val")) == "ok_val"
    with pytest.raises(ValueError, match=r"\[Chex\] Assertion failed: invalid batch"):
        alg.raise_chex_validation_boundary(
            Invalid(NonEmpty(head=f_shape)),
            custom_message="invalid batch",
            include_default_message=False,
            exception_type=ValueError,
        )


def test_validated_newtype_identifiers_and_smart_constructors() -> None:
    """Cover CanonicalAxisIndex, ValidatedShape, DimensionSymbol, PlatformName, and count/order constructors."""
    ax_neg = alg.validate_axis_index(-1, 3)
    assert isinstance(ax_neg, Ok) and int(ax_neg.value) == 2
    ax_pos = alg.validate_axis_index(1, 3)
    assert isinstance(ax_pos, Ok) and int(ax_pos.value) == 1
    assert isinstance(alg.validate_axis_index(True, 3), Err)
    assert isinstance(alg.validate_axis_index(0, 0), Err)
    assert isinstance(alg.validate_axis_index(4, 3), Err)
    assert isinstance(alg.validate_axis_index(-4, 3), Err)

    sh_ok = alg.validate_shape_dims((2, 0, 4), "assert_shape")
    assert isinstance(sh_ok, Valid) and tuple(sh_ok.value) == (2, 0, 4)
    sh_bad = alg.validate_shape_dims((True, -3, 2), "assert_shape")
    assert isinstance(sh_bad, Invalid) and len(sh_bad.errors) == 2

    sym_ok = alg.parse_dimension_symbol("B")
    assert isinstance(sym_ok, Ok) and str(sym_ok.value) == "B"
    assert isinstance(alg.parse_dimension_symbol(""), Err)
    assert isinstance(alg.parse_dimension_symbol("BT"), Err)
    assert isinstance(alg.parse_dimension_symbol("3"), Err)
    assert isinstance(alg.parse_dimension_symbol("β"), Err)

    plat_ok = alg.parse_platform_name(" GPU ")
    assert isinstance(plat_ok, Ok) and str(plat_ok.value) == "gpu"
    assert isinstance(alg.parse_platform_name("asic"), Err)

    cnt_ok = alg.validate_positive_device_count(4)
    assert isinstance(cnt_ok, Ok) and int(cnt_ok.value) == 4
    assert isinstance(alg.validate_positive_device_count(0), Err)
    assert isinstance(alg.validate_positive_device_count(True), Err)

    ord_ok = alg.validate_diff_order(2)
    assert isinstance(ord_ok, Ok) and int(ord_ok.value) == 2
    assert isinstance(alg.validate_diff_order(0), Err)
    assert isinstance(alg.validate_diff_order(False), Err)

    # Verify Tier-0 ml_switcheroo_types re-exported scalars, smart constructors, and witnesses
    pos_res = alg.parse_positive_int(3)
    assert isinstance(pos_res, Ok) and int(pos_res.value) == 3
    nonneg_res = alg.parse_non_negative_int(0)
    assert isinstance(nonneg_res, Ok) and int(nonneg_res.value) == 0
    nnf_res = alg.parse_non_negative_float(0.5)
    assert isinstance(nnf_res, Ok) and float(nnf_res.value) == 0.5
    unit_res = alg.parse_unit_interval_float(0.25)
    assert isinstance(unit_res, Ok) and float(unit_res.value) == 0.25
    seed_res = alg.parse_seed_u32(42)
    assert isinstance(seed_res, Ok) and int(seed_res.value) == 42
    c_shape = alg.validate_concrete_shape((2, 4))
    assert isinstance(c_shape, Valid) and tuple(c_shape.value) == (2, 4)

    assert alg.FLOAT_EQ.eq(1.25, 1.25) is True
    assert alg.FLOAT_ORD.compare(1.0, 2.0) is Ordering.LT
    assert isinstance(alg.FLOAT_HASH.hash_value(1.25), int)
    tup_int_eq = alg.tuple_eq(alg.INT_EQ)
    tup_int_ord = alg.tuple_ord(alg.INT_ORD)
    assert tup_int_eq.eq((1, 2), (1, 2)) is True
    assert tup_int_ord.compare((1, 2), (1, 3)) is Ordering.LT


def test_frontend_dialect_contract_and_defensive_branches() -> None:
    """Verify ZERO_CHEX_DIALECT_CONTRACT laws and cover all defensive branches in dialect.py."""
    law_res = alg.verify_zero_chex_dialect_contract()
    assert isinstance(law_res, Valid)

    # Exercise all ZeroArray.dtype variants in ZERO_CHEX_ARRAY_ISO
    iso = alg.ZERO_CHEX_ARRAY_ISO
    dtype_variants: tuple[ZeroArray, ...] = (
        ZeroArray([1.0, 2.0], shape=(2,), dtype=CompilerDType.float32),
        ZeroArray([1.0, 2.0], shape=(2,), dtype=DType.float64),
        ZeroArray([1.0, 2.0], shape=(2,), dtype=_NamedDTypeStub("float32")),
        ZeroArray([True, False], shape=(2,), dtype=bool),
        ZeroArray([1, 2], shape=(2,), dtype=int),
        ZeroArray([1 + 2j], shape=(1,), dtype=complex),
        ZeroArray([1.0], shape=(1,), dtype=float),
        ZeroArray([], shape=(0, 2), dtype="float32"),
    )
    for z_arr in dtype_variants:
        to_res = iso.to_target(z_arr)
        assert isinstance(to_res, Ok)
        assert to_res.value.shape == z_arr.shape
        back_res = iso.from_target(to_res.value)
        assert isinstance(back_res, Ok)
        assert back_res.value.shape == z_arr.shape

    bad_z = ZeroArray([1.0], shape=(1,), dtype="completely_unknown_dtype")
    assert isinstance(iso.to_target(bad_z), Err)

    str_tensor = CompilerTensor(["a"], TensorConfig(shape=(1,), dtype=CompilerDType.string))
    assert isinstance(iso.from_target(str_tensor), Err)

    # DType & Device codecs
    assert alg.ZERO_CHEX_DTYPE_CODEC.encode("DType.float64") == CompilerDType.float64
    assert alg.ZERO_CHEX_DTYPE_CODEC.encode("unknown_dtype") == CompilerDType.float32
    assert alg.ZERO_CHEX_DTYPE_CODEC.decode(CompilerDType.int32) == Ok("int32")
    assert isinstance(alg.ZERO_CHEX_DTYPE_CODEC.decode(CompilerDType.string), Err)

    assert alg.ZERO_CHEX_DEVICE_CODEC.encode(Device("gpu", 2)) == CompilerDevice("gpu", 2)
    assert alg.ZERO_CHEX_DEVICE_CODEC.decode(CompilerDevice("tpu", 1)) == Ok(Device("tpu", 1))
    neg_dev = CompilerDevice.model_construct(device_type=alg.DeviceType.CPU, index=-1)
    assert isinstance(alg.ZERO_CHEX_DEVICE_CODEC.decode(neg_dev), Err)
    assert isinstance(alg.ZERO_CHEX_DEVICE_CODEC.decode(CompilerDevice("webgpu", 0)), Err)

    # RNG discipline error branches
    rng = alg.ZERO_CHEX_RNG_WITNESS
    good_key = ZeroArray([0, 1], shape=(2,), dtype="int32")
    bad_shape_key = ZeroArray([0, 1, 2], shape=(3,), dtype="int32")
    bad_dtype_key = ZeroArray([0, 1], shape=(2,), dtype="invalid_rng_dtype")

    assert isinstance(rng.split_key(good_key, 0), Err)
    assert isinstance(rng.split_key(bad_shape_key, 2), Err)
    assert isinstance(rng.split_key(bad_dtype_key, 2), Err)
    assert isinstance(rng.to_canonical_seed(bad_shape_key), Err)
    bad_seed_res = iso.to_target(bad_shape_key)
    assert isinstance(bad_seed_res, Ok)
    assert isinstance(rng.from_canonical_seed(bad_seed_res.value), Err)

    with patch("zero_chex._algebra.dialect._prng_split", return_value=None):
        assert isinstance(rng.split_key(good_key, 2), Err)

    # Functionalized module reconstruct & linear forward error branches
    samples = dialect_mod.build_default_chex_dialect_samples()
    sample_mod = samples.sample_modules[0]
    f_res = dialect_mod.functionalize_chex_module(sample_mod)
    assert isinstance(f_res, Ok)
    f_mod = f_res.value

    assert isinstance(f_mod.reconstruct([samples.sample_inputs[0]], f_mod.non_trainable_buffers), Err)
    assert isinstance(f_mod.reconstruct({"w": [samples.sample_inputs[0]]}, f_mod.non_trainable_buffers), Err)
    assert isinstance(f_mod.reconstruct(f_mod.trainable_params, [samples.sample_inputs[0]]), Err)

    assert isinstance(
        f_mod.pure_forward([samples.sample_inputs[0]], f_mod.non_trainable_buffers, samples.sample_inputs),
        Err,
    )
    assert isinstance(f_mod.pure_forward(f_mod.trainable_params, f_mod.non_trainable_buffers, ()), Err)
    assert isinstance(f_mod.pure_forward({}, f_mod.non_trainable_buffers, samples.sample_inputs), Err)
    with patch("zero_chex._algebra.dialect._compiler_add", return_value=1.0):
        assert isinstance(
            f_mod.pure_forward(f_mod.trainable_params, f_mod.non_trainable_buffers, samples.sample_inputs),
            Err,
        )


def test_typeclass_witnesses_monoidal_folds_and_proven_graph_pipeline() -> None:
    """Cover Device/ZeroArray/PyTreeDef witnesses, monoidal PyTree folds, and ProvenGraph IR pipeline."""
    d_cpu0 = Device("cpu", 0)
    d_cpu1 = Device("cpu", 1)
    d_gpu0 = Device("gpu", 0)
    d_custom = Device("custom_asic", 3)

    assert alg.DEVICE_EQ.eq(d_cpu0, Device("cpu", 0)) is True
    assert alg.DEVICE_EQ.neq(d_cpu0, d_gpu0) is True
    assert alg.DEVICE_EQ.eq(d_custom, Device("custom_asic", 3)) is True
    assert alg.DEVICE_HASH.hash_value(d_cpu0) == alg.DEVICE_HASH.hash_value(Device("cpu", 0))
    assert alg.DEVICE_ORD.compare(d_cpu0, d_cpu1) is Ordering.LT
    assert alg.DEVICE_ORD.compare(d_gpu0, d_cpu1) is Ordering.GT
    assert alg.DEVICE_ORD.compare(d_cpu0, Device("cpu", 0)) is Ordering.EQ
    assert "Device(" in alg.DEVICE_PRETTY.render(d_cpu0)
    t0_cpu0 = d_cpu0.to_tier0_device()
    expected_t0 = alg.Tier0Device(device_type=alg.DeviceType.CPU, index=0)
    assert t0_cpu0 is not None and alg.TIER0_DEVICE_EQ.eq(t0_cpu0, expected_t0)

    z1 = ZeroArray([1.0, 2.0], shape=(2,))
    z2 = ZeroArray([1.0, 2.0], shape=(2,))
    assert alg.ZERO_ARRAY_EQ.eq(z1, z2) is True
    assert alg.ZERO_ARRAY_HASH.hash_value(z1) == alg.ZERO_ARRAY_HASH.hash_value(z2)
    assert "ZeroArray(" in alg.ZERO_ARRAY_PRETTY.render(z1)

    td1 = PyTreeDef(node_type="tuple", keys=(0,), children=(PyTreeDef(),))
    td2 = PyTreeDef(node_type="tuple", keys=(0,), children=(PyTreeDef(),))
    assert alg.PYTREE_DEF_EQ.eq(td1, td2) is True
    assert alg.PYTREE_DEF_HASH.hash_value(td1) == alg.PYTREE_DEF_HASH.hash_value(td2)
    assert "PyTreeDef(" in alg.PYTREE_DEF_PRETTY.render(td1)

    combined_checks = alg.CHEXIFY_CHECKS_MONOID.mconcat(
        (ChexifyChecks.user, ChexifyChecks.nan, ChexifyChecks.index, ChexifyChecks.div)
    )
    assert combined_checks == ChexifyChecks.all
    combined_msgs = alg.CHEXIFY_MESSAGES_MONOID.combine(("e1",), ("e2",))
    assert combined_msgs == ("e1", "e2")

    assert alg.pytree_leaves_all([2, 4, 6], lambda v: v % 2 == 0) is True
    assert alg.pytree_leaves_all([2, 3, 6], lambda v: v % 2 == 0) is False
    assert alg.pytree_leaves_any([1, 3, 4], lambda v: v % 2 == 0) is True
    assert alg.pytree_leaves_any([1, 3, 5], lambda v: v % 2 == 0) is False

    # Valid DAG -> compile_verified_chex_graph -> freeze_chex_graph
    dag = LogicalGraph(name="chex_verified_dag")
    dag.nodes["x"] = LogicalNode(id="x", op_type="Input", inputs=[], shape_metadata=(2, 3))
    dag.nodes["y"] = LogicalNode(id="y", op_type="Relu", inputs=["x"], shape_metadata=(2, 3))
    dag.outputs.append("y")

    proven_res = alg.compile_verified_chex_graph(dag)
    assert isinstance(proven_res, Ok)
    frozen = alg.freeze_chex_graph(proven_res.value.thaw())
    assert alg.FROZEN_LOGICAL_GRAPH_EQ.eq(frozen, frozen) is True
    assert isinstance(alg.FROZEN_LOGICAL_GRAPH_HASH.hash_value(frozen), int)

    # Cyclic graph -> Err(IrUpstreamDomainFault(GraphCycleDiagnosticError))
    cyc = LogicalGraph(name="cyclic_chex_graph")
    cyc.nodes["a"] = LogicalNode(id="a", op_type="Relu", inputs=["b"], shape_metadata=(2,))
    cyc.nodes["b"] = LogicalNode(id="b", op_type="Relu", inputs=["a"], shape_metadata=(2,))
    assert isinstance(alg.compile_verified_chex_graph(cyc), Err)

    # Schema and sharding Invalid -> Err branches
    diag = NonEmpty(head=ValidationError(node_id="y", attribute="op_type", message="bad", level=ValidationLevel.ERROR))
    with patch("zero_chex._algebra.witnesses.upgrade_to_schema_valid", return_value=Invalid(diag)):
        assert isinstance(alg.compile_verified_chex_graph(dag), Err)
    with patch("zero_chex._algebra.witnesses.upgrade_to_sharding_valid", return_value=Invalid(diag)):
        assert isinstance(alg.compile_verified_chex_graph(dag), Err)


def test_check_function_coverage_script_branches(tmp_path: Path) -> None:
    """Verify 100% line and branch coverage of ``scripts/check_function_coverage.py``.

    Args:
        tmp_path: Pytest temporary directory path.
    """
    import json
    import sys

    from scripts import check_function_coverage as cfc

    missing_cov = tmp_path / "missing_cov.json"
    assert cfc.check_function_coverage(missing_cov, ()) == [f"{missing_cov}: coverage JSON file does not exist"]

    src_dir = tmp_path / "pkg"
    src_dir.mkdir()
    mod_file = src_dir / "sample.py"
    mod_file.write_text(
        '"""Sample module."""\n'
        "from typing import Protocol, overload\n"
        "class P(Protocol):\n"
        '    """Protocol doc."""\n'
        "    def stub(self) -> int:\n"
        '        """Stub doc."""\n'
        "        ...\n"
        "@overload\n"
        "def f(x: int) -> int: ...\n"
        "@overload\n"
        "def f(x: str) -> str: ...\n"
        "def f(x: int | str) -> int | str:\n"
        '    """Impl doc.\n\n    Args:\n        x: Input.\n    """\n'
        "    def helper() -> int:\n"
        '        """Helper doc."""\n'
        "        return 1\n"
        "    _ = helper()\n"
        "    return x\n"
        "class Decorated:\n"
        '    """Class doc."""\n'
        "    @property\n"
        "    def unexecuted_prop(self) -> int:\n"
        '        """Prop doc."""\n'
        "        return 42\n",
        encoding="utf-8",
    )
    untracked_file = src_dir / "untracked.py"
    untracked_file.write_text('"""Untracked."""\nx: int = 1\n', encoding="utf-8")

    cov_file = tmp_path / "cov.json"
    cov_file.write_text(
        json.dumps(
            {
                "files": {
                    mod_file.as_posix(): {
                        "executed_lines": [18, 20, 21, 22],
                        "excluded_lines": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    dir_violations = cfc.check_function_coverage(cov_file, (str(src_dir),))
    assert any("unexecuted_prop" in v for v in dir_violations)
    assert any("File missing from coverage report" in v for v in dir_violations)

    full_cov_file = tmp_path / "full_cov.json"
    full_cov_file.write_text(
        json.dumps(
            {
                "files": {
                    f"/prefix/{mod_file.as_posix().lstrip('/')}": {
                        "executed_lines": [18, 20, 21, 22, 28],
                        "excluded_lines": [],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert cfc.main([str(full_cov_file), str(mod_file)]) == 0

    with (
        patch.object(sys, "argv", ["check_function_coverage.py"]),
        patch("scripts.check_function_coverage.check_function_coverage", return_value=["pkg/sample.py:24: unexecuted"]),
    ):
        assert cfc.main(None) == 1
