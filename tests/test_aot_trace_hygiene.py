"""Regression tests for AoT trace hygiene, graph input immutability, and grounding."""

from __future__ import annotations

import pytest
import zero_jax
import zero_jax.numpy as jnp
from ml_switcheroo_compiler.tracing.tracer import ProxyTensor, TracerSession
from ml_switcheroo_ir import LogicalNode
from ml_switcheroo_ir.validation.grounding import audit_graph_grounding

from zero_chex import (
    assert_axis_dimension,
    assert_equal_rank,
    assert_equal_shape,
    assert_rank,
    assert_shape,
    assert_trees_all_finite,
    assert_type,
    chexify,
)
from zero_chex._src.asserts_internal import (
    RUNTIME_STATE,
    emit_chex_ir_assertion,
    extract_traced_proxy,
    inspect_traced_proxy_non_finite_literal,
    traced_ir_assertions_scope,
)


def test_aot_trace_hygiene_outside_chexify() -> None:
    """Verify assertions inside TracerSession never mutate graph.inputs or emit domain='chex' nodes outside chexify."""
    closed_over_proxy = ProxyTensor("closed_over_weight", (4, 8), dtype="float32")
    closed_info = extract_traced_proxy(closed_over_proxy)
    assert closed_info is not None
    assert inspect_traced_proxy_non_finite_literal(closed_info) is None

    with TracerSession(name="CleanForwardGraph") as session:
        x_in = ProxyTensor("x_in", (2, 4), dtype="float32")
        assert session.graph.inputs == ["x_in"]
        x_info = extract_traced_proxy(x_in)
        assert x_info is not None
        assert inspect_traced_proxy_non_finite_literal(x_info) is None

        # Structural & value assertions on both grounded input and closed-over proxy
        assert_rank(x_in, 2)
        assert_rank(closed_over_proxy, 2)
        assert_shape(x_in, (2, 4))
        assert_equal_rank([x_in, closed_over_proxy])
        assert_equal_shape([x_in, ProxyTensor("x_in_peer", (2, 4), dtype="float32")])
        assert_axis_dimension(x_in, 1, 4)
        assert_type(x_in, "float32")
        assert_trees_all_finite({"x": x_in, "w": closed_over_proxy})

        # Add finite Constant nodes (scalar, list, and string-valued) and verify finiteness check passes cleanly
        session.graph.nodes["const_fin_scalar"] = LogicalNode(
            id="const_fin_scalar",
            op_type="Constant",
            inputs=[],
            outputs=["const_fin_scalar"],
            attributes={"value": 2.5},
            shape_metadata=(),
        )
        session.graph.nodes["const_fin_list"] = LogicalNode(
            id="const_fin_list",
            op_type="Constant",
            inputs=[],
            outputs=["const_fin_list"],
            attributes={"value": [True, 1.0, 2.0]},
            shape_metadata=(3,),
        )
        session.graph.nodes["const_non_num"] = LogicalNode(
            id="const_non_num",
            op_type="Constant",
            inputs=[],
            outputs=["const_non_num"],
            attributes={"value": "opaque"},
            shape_metadata=(),
        )
        p_fin_scalar = ProxyTensor("const_fin_scalar", (), dtype="float32")
        p_fin_list = ProxyTensor("const_fin_list", (3,), dtype="float32")
        p_non_num = ProxyTensor("const_non_num", (), dtype="float32")
        assert_trees_all_finite({"s": p_fin_scalar, "l": p_fin_list, "o": p_non_num})

        # Closed-over proxy must never be injected into formal graph.inputs
        assert "closed_over_weight" not in session.graph.inputs
        assert session.graph.inputs == ["x_in", "x_in_peer"]

        # Zero domain='chex' nodes emitted outside chexify
        chex_nodes = [n for n in session.graph.nodes.values() if n.domain == "chex"]
        assert chex_nodes == []

        # Immediate trace-time AssertionError on rank, shape, axis, dtype, and literal NaN/Inf mismatches
        with pytest.raises(AssertionError, match="Expected rank"):
            assert_rank(x_in, 3)
        with pytest.raises(AssertionError, match="does not match expected pattern"):
            assert_shape(x_in, (2, 9))
        with pytest.raises(AssertionError, match="equal to 9"):
            assert_axis_dimension(x_in, 1, 9)
        with pytest.raises(AssertionError, match="type"):
            assert_type(x_in, "int32")

        session.graph.nodes["const_nan_scalar"] = LogicalNode(
            id="const_nan_scalar",
            op_type="Constant",
            inputs=[],
            outputs=["const_nan_scalar"],
            attributes={"value": float("nan")},
            shape_metadata=(),
        )
        session.graph.nodes["const_inf_list"] = LogicalNode(
            id="const_inf_list",
            op_type="Constant",
            inputs=[],
            outputs=["const_inf_list"],
            attributes={"value": [1.0, float("inf")]},
            shape_metadata=(2,),
        )
        p_nan_scalar = ProxyTensor("const_nan_scalar", (), dtype="float32")
        p_inf_list = ProxyTensor("const_inf_list", (2,), dtype="float32")
        with pytest.raises(AssertionError, match="non-finite"):
            assert_trees_all_finite({"bad_nan": p_nan_scalar})
        with pytest.raises(AssertionError, match="non-finite"):
            assert_trees_all_finite({"bad_inf": p_inf_list})

        session.graph.outputs = ["x_in"]

    audit_report = audit_graph_grounding(session.graph)
    assert audit_report.hallucination_score == 0.0
    assert audit_report.ungrounded_count == 0


def test_aot_chex_ir_emission_inside_chexify_and_explicit_scope() -> None:
    """Verify domain='chex' nodes are emitted inside chexify / traced_ir_assertions_scope without mutating inputs."""
    ungrounded_pre = ProxyTensor("pre_ungrounded", (2, 4), dtype="float32")
    ungrounded_info = extract_traced_proxy(ungrounded_pre)
    assert ungrounded_info is not None

    with traced_ir_assertions_scope(True), TracerSession(name="ExplicitChexScope") as scoped_session:
        # Only ungrounded proxies -> returns None without mutating active_graph.inputs
        assert emit_chex_ir_assertion("AssertRank", [ungrounded_info]) is None
        assert "pre_ungrounded" not in scoped_session.graph.inputs

        x_scoped = ProxyTensor("x_scoped", (2, 4), dtype="float32")
        assert_rank(x_scoped, 2)
        assert_trees_all_finite({"x": x_scoped, "pre": ungrounded_pre})
        assert "pre_ungrounded" not in scoped_session.graph.inputs
        scoped_chex = [n.op_type for n in scoped_session.graph.nodes.values() if n.domain == "chex"]
        assert "AssertRank" in scoped_chex
        assert "AssertAllFinite" in scoped_chex

    # Also verify chexify context (in_chexify_context > 0) emits domain='chex' nodes during AoT tracing
    with TracerSession(name="ChexifyContextTrace") as chexify_session:
        RUNTIME_STATE.in_chexify_context += 1
        try:
            x_cx = ProxyTensor("x_cx", (2, 4), dtype="float32")
            assert_rank(x_cx, 2)
            assert_trees_all_finite({"x": x_cx})
        finally:
            RUNTIME_STATE.in_chexify_context -= 1
        cx_ops = [n.op_type for n in chexify_session.graph.nodes.values() if n.domain == "chex"]
        assert "AssertRank" in cx_ops
        assert "AssertAllFinite" in cx_ops

    # End-to-end chexify(zero_jax.jit(...)) execution sanity check
    def _checked_double(arr: jnp.ndarray) -> jnp.ndarray:
        """Validate 1-D float32 input and double it.

        Args:
            arr: Input 1-D array.

        Returns:
            Doubled 1-D array.
        """
        assert_rank(arr, 1)
        assert_trees_all_finite(arr)
        return arr * 2.0

    checked_fn = chexify(zero_jax.jit(_checked_double))
    out = checked_fn(jnp.array([1.5, -2.0], dtype="float32"))
    assert out.tolist() == [3.0, -4.0]
