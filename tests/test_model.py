"""Tests for the electrical model, its identifiers and its Parquet round trip."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from gridfm_datakit_distr.io import model_parquet, schema
from gridfm_datakit_distr.io.writer import DatasetWriter
from gridfm_datakit_distr.model.electrical import GROUND, ElectricalModel, Element, Node
from gridfm_datakit_distr.model.extraction import build_plan
from gridfm_datakit_distr.model.ids import base_variant_id, split_variant_id, variant_id
from gridfm_datakit_distr.model.source import Source

Y_LINE = np.array([[2 - 4j, -(2 - 4j)], [-(2 - 4j), 2 - 4j]])  # 1-conductor series branch
Y_CAP = np.array([[0.5j, -0.5j], [-0.5j, 0.5j]])  # capacitor: terminal 2 grounded
Y_TR = np.array([[10 - 30j, -(10 - 30j)], [-(10 - 30j), 10 - 30j]])


def small_model(variant: str = "net/v0000") -> ElectricalModel:
    """src --line-- n1 --transformer(tap-dependent)-- n2, capacitor at n1, load at n2."""
    nodes = [
        Node(0, "src", "a", "src.1", 0.23, is_source=True),
        Node(1, "n1", "a", "n1.1", 0.23),
        Node(2, "n2", "a", "n2.1", 0.23, is_grounded=True, r_ground_ohm=5.0, x_ground_ohm=0.0),
    ]
    elements = [
        Element(0, "Line.l1", "line", True, [[0], [1]], Y_LINE.copy(), rating_a=400.0),
        Element(1, "Capacitor.c1", "capacitor", True, [[1], [GROUND]], Y_CAP.copy()),
        Element(2, "Transformer.t1", "transformer", True, [[1], [2]], Y_TR.copy(),
                is_tap_dependent=True, rating_va=250e3),
        Element(3, "Load.ld", "load", False, [[2, GROUND]], n_phases=1, is_delta=False),
        Element(4, "Line.spare", "line", True, [[1], [2]], enabled=False),
    ]  # fmt: skip
    return ElectricalModel("net", variant, nodes, elements)


def tables_of(model: ElectricalModel, state_id: str) -> dict[str, pa.Table]:
    """The variant-level tables of ``model`` and the ``states/yprim_state`` rows of its state."""
    tables = model_parquet.variant_level_tables(model)
    state = model_parquet.state_table(model, state_id)
    assert state is not None
    return {**tables, model_parquet.YPRIM_STATE: state}


# ---------------------------------------------------------------- ids


def test_variant_ids() -> None:
    assert variant_id("csiro_enwl/n01_f1", 7) == "csiro_enwl/n01_f1/v0007"
    assert split_variant_id("csiro_enwl/n01_f1/v0007") == ("csiro_enwl/n01_f1", "v0007")
    assert split_variant_id(base_variant_id("ieee13")) == ("ieee13", "base")
    with pytest.raises(ValueError, match="variant index"):
        variant_id("ieee13", 10_000)
    with pytest.raises(ValueError, match="not a variant id"):
        split_variant_id("ieee13")


# ---------------------------------------------------------------- admittance and currents


def test_ybus_of_a_small_model() -> None:
    model = small_model()
    y = model.ybus().toarray()
    expected = np.zeros((3, 3), dtype=complex)
    expected[np.ix_([0, 1], [0, 1])] += Y_LINE
    expected[1, 1] += Y_CAP[0, 0]
    expected[np.ix_([1, 2], [1, 2])] += Y_TR
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(model.source_nodes(), [0])


def test_the_plan_gives_element_currents_that_sum_to_ybus_v() -> None:
    model = small_model()
    plan = build_plan(model)
    v = np.array([230 + 0j, 228 - 2j, 226 - 4j])
    currents = plan.currents(v)
    expected = np.concatenate([Y_LINE @ v[[0, 1]], Y_CAP @ np.array([v[1], 0]), Y_TR @ v[[1, 2]]])
    np.testing.assert_allclose(currents, expected, rtol=1e-15)
    assert plan.select.shape == (6, 3)
    assert plan.select[3].nnz == 0  # the grounded capacitor terminal
    np.testing.assert_allclose(plan.select.T @ currents, model.ybus() @ v, rtol=1e-15)


def test_model_validation() -> None:
    node = Node(0, "a", "a", "a.1", 0.23)
    with pytest.raises(ValueError, match="expected 0"):
        ElectricalModel("n", "n/base", [Node(1, "a", "a", "a.1", 0.23)], [])
    bad = Element(0, "Line.x", "line", True, [[0], [3]], Y_LINE)
    with pytest.raises(ValueError, match="out of range"):
        ElectricalModel("n", "n/base", [node], [bad])
    with pytest.raises(ValueError, match="complex128"):
        Element(0, "Line.x", "line", True, [[0], [0]], np.eye(3, dtype=complex))
    with pytest.raises(ValueError, match="different numbers"):
        Element(0, "Line.x", "line", True, [[0], [0, 0]])
    no_yprim = Element(0, "Line.x", "line", True, [[0], [0]])
    model = ElectricalModel("n", "n/base", [node], [no_yprim])
    with pytest.raises(ValueError, match="without Yprim"):
        model.ybus()


@st.composite
def random_models(draw: st.DrawFn) -> ElectricalModel:
    n = draw(st.integers(1, 6))
    values = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)
    elements = []
    for k in range(draw(st.integers(0, 6))):
        n_cond = draw(st.integers(1, 3))
        terminals = [[draw(st.integers(GROUND, n - 1)) for _ in range(n_cond)] for _ in range(2)]
        shape = (2 * n_cond, 2 * n_cond)
        re = draw(arrays(np.float64, shape, elements=values))
        im = draw(arrays(np.float64, shape, elements=values))
        y = re + 1j * im
        elements.append(Element(k, f"Line.l{k}", "line", True, terminals, y))
    nodes = [Node(i, f"b{i}", "a", f"b{i}.1", 0.23) for i in range(n)]
    return ElectricalModel("net", "net/v0000", nodes, elements)


@settings(max_examples=200, deadline=None)
@given(random_models())
def test_ybus_equals_dense_assembly(model: ElectricalModel) -> None:
    dense = np.zeros((model.n_nodes, model.n_nodes), dtype=complex)
    for element in model.pd_elements():
        assert element.yprim is not None
        local = element.local_nodes()
        for a, node_a in enumerate(local):
            for b, node_b in enumerate(local):
                if node_a != GROUND and node_b != GROUND:
                    dense[node_a, node_b] += element.yprim[a, b]
    np.testing.assert_allclose(model.ybus().toarray(), dense, rtol=1e-12, atol=1e-9)


# ---------------------------------------------------------------- Parquet round trip


def test_parquet_round_trip(tmp_path: Path) -> None:
    model = small_model()
    tables = tables_of(model, state_id="s1")
    names = (
        model_parquet.NODES,
        model_parquet.ELEMENTS,
        model_parquet.TERMINALS,
        model_parquet.YPRIM,
    )
    assert set(tables) == {*names, model_parquet.YPRIM_STATE}  # a subset of the dataset's tables
    writer = DatasetWriter(tmp_path)
    for name, table in tables.items():
        writer.write_table(name, table, schema.TABLES[name])  # schemas checked
    read = {name: pq.read_table(tmp_path / f"{name}.parquet") for name in tables}
    back = model_parquet.from_tables(read, model.variant_id, state_id="s1")
    assert back == model
    elements = read[model_parquet.ELEMENTS]
    assert elements["n_phases"].to_pylist() == [None, None, None, 1, None]
    assert elements["is_delta"].to_pylist() == [None, None, None, False, None]
    np.testing.assert_array_equal(back.ybus().toarray(), model.ybus().toarray())


def test_tap_dependent_yprim_needs_its_state(tmp_path: Path) -> None:
    model = small_model()
    back = model_parquet.from_tables(model_parquet.variant_level_tables(model), model.variant_id)
    assert back.elements[2].yprim is None
    with pytest.raises(ValueError, match="without Yprim"):
        back.ybus()


def test_a_state_yprim_of_zeros_reads_back_as_zeros() -> None:
    """An element whose Yprim at the state is all zero (a switched capacitor with every step
    open) has no stored entries: with its state given it reads back as zeros, not as missing."""
    model = small_model()
    model.elements[2] = replace(
        model.elements[2], element_class="capacitor", yprim=np.zeros_like(Y_TR)
    )
    tables = tables_of(model, state_id="s1")
    assert tables[model_parquet.YPRIM_STATE].num_rows == 0
    back = model_parquet.from_tables(tables, model.variant_id, "s1")
    np.testing.assert_array_equal(back.elements[2].yprim, model.elements[2].yprim)
    back.ybus()  # no element without Yprim


def test_an_unknown_state_is_an_error() -> None:
    """A transformer's Yprim is never all zero: no rows for the state means it is not there."""
    model = small_model()
    tables = tables_of(model, state_id="s1")
    model_parquet.from_tables(tables, model.variant_id, "s1")
    with pytest.raises(ValueError, match="no stored Yprim for state 's2'"):
        model_parquet.from_tables(tables, model.variant_id, "s2")


def test_a_state_missing_a_transformers_rows_is_an_error() -> None:
    """A non-empty ``states/yprim_state`` slice that lacks an enabled tap-dependent
    transformer's rows must not silently open-circuit it: :func:`with_state_yprims` refuses,
    naming the state and the element. A switched capacitor's rows may be absent (its Yprim is
    all zero when open) and are filled in."""
    model = small_model()
    model.elements[1] = replace(model.elements[1], is_tap_dependent=True)  # a switched capacitor
    tables = tables_of(model, state_id="s1")
    state = tables[model_parquet.YPRIM_STATE]
    rows = state.to_pylist()
    assert {r["element_idx"] for r in rows} == {1, 2}  # the capacitor and the transformer
    base = model_parquet.from_tables(
        {k: v for k, v in tables.items() if k != model_parquet.YPRIM_STATE}, model.variant_id
    )
    partial = pa.Table.from_pylist([r for r in rows if r["element_idx"] != 2], schema=state.schema)
    assert 0 < partial.num_rows < state.num_rows  # non-empty: the capacitor's rows remain
    with pytest.raises(ValueError, match="no stored Yprim for state 's1'"):
        model_parquet.with_state_yprims(base, partial, "s1")
    only_transformer = pa.Table.from_pylist(
        [r for r in rows if r["element_idx"] == 2], schema=state.schema
    )
    back = model_parquet.with_state_yprims(base, only_transformer, "s1")
    assert np.all(np.asarray(back.elements[1].yprim) == 0)  # the open capacitor, zero-filled
    assert np.all(np.asarray(back.elements[2].yprim) != 0)  # the transformer, restored


def test_a_state_onto_the_base_model_equals_the_rebuilt_model() -> None:
    """:func:`with_state_yprims` on the model rebuilt without a state gives the model rebuilt at
    the state."""
    model = small_model()
    tables = tables_of(model, state_id="s1")
    state = tables.pop(model_parquet.YPRIM_STATE)
    base = model_parquet.from_tables(tables, model.variant_id)
    assert model_parquet.with_state_yprims(base, state, "s1") == model
    with pytest.raises(ValueError, match="no stored Yprim"):
        model_parquet.with_state_yprims(base, state.slice(0, 0), "s2")
    with pytest.raises(ValueError, match="no stored Yprim"):
        model_parquet.with_state_yprims(base, None, "s2")
    # all zero at a state: no rows, zeros
    model.elements[2] = replace(
        model.elements[2], element_class="capacitor", yprim=np.zeros_like(Y_TR)
    )
    tables = tables_of(model, state_id="s1")
    state = tables.pop(model_parquet.YPRIM_STATE)
    assert state.num_rows == 0
    base = model_parquet.from_tables(tables, model.variant_id)
    assert model_parquet.with_state_yprims(base, None, "s1") == model


def test_tables_with_several_variants(tmp_path: Path) -> None:
    a, b = small_model("net/v0000"), small_model("net/v0001")
    b.elements[0] = replace(b.elements[0], yprim=2 * Y_LINE)
    ta, tb = tables_of(a, "sa"), tables_of(b, "sb")
    merged = {name: pa.concat_tables([ta[name], tb[name]]) for name in ta}
    assert model_parquet.from_tables(merged, "net/v0001", "sb") == b
    assert model_parquet.from_tables(merged, "net/v0000", "sa") == a


def test_tables_match_their_schemas() -> None:
    for name, table in tables_of(small_model(), state_id="s1").items():
        schema.check_schema(table, schema.TABLES[name], name)
    with pytest.raises(ValueError, match="does not match"):
        schema.check_schema(pa.table({"x": [1]}), schema.NODES, "variants/nodes")


def test_the_nominal_voltage_round_trips() -> None:
    model = small_model()
    model.nodes[1] = replace(model.nodes[1], kv_nominal_ln=0.22)
    back = model_parquet.from_tables(tables_of(model, "s1"), model.variant_id, "s1")
    assert [n.kv_nominal_ln for n in back.nodes] == [None, 0.22, None]
    assert back.nodes[1].nominal_v_ln == 220.0
    assert back.nodes[0].nominal_v_ln == back.nodes[0].kv_base_ln * 1e3


def test_ratings_are_stored_as_float32() -> None:
    model = small_model()
    model.elements[0] = replace(model.elements[0], rating_a=400.1)
    back = model_parquet.from_tables(tables_of(model, "s1"), model.variant_id, "s1")
    assert back.elements[0].rating_a == float(np.float32(400.1))


def test_tables_are_referentially_consistent() -> None:
    from tests.integrity import check_variant_tables

    a, b = small_model("net/v0000"), small_model("net/v0001")
    ta, tb = tables_of(a, "sa"), tables_of(b, "sb")
    merged = {name: pa.concat_tables([ta[name], tb[name]]) for name in ta}
    assert check_variant_tables(merged) == []
    broken = dict(merged)
    terms = merged[model_parquet.TERMINALS]
    broken[model_parquet.TERMINALS] = terms.set_column(
        terms.schema.get_field_index("node_idx"),
        "node_idx",
        pa.array([7] * terms.num_rows, pa.int32()),
    )
    assert any("node_idx outside" in p for p in check_variant_tables(broken))


def test_from_tables_reads_only_the_model_tables() -> None:
    model = small_model()
    tables = {**tables_of(model, "s1"), "other/table": pa.table({"x": [1]})}
    assert model_parquet.from_tables(tables, model.variant_id, "s1") == model


def test_the_source_round_trips() -> None:
    nodes = [Node(k, "src", c, f"src.{k + 1}", 0.23, is_source=True) for k, c in enumerate("abc")]
    vsource = Element(0, "Vsource.source", "vsource", False, [[0, 1, 2], [GROUND] * 3])
    model = ElectricalModel("net", "net/v0000", nodes, [vsource])
    y_s = np.array([[3 - 9j, 1 + 1j, 0], [1 + 1j, 3 - 9j, 0], [0, 0, 2 - 5j]])
    source = Source(np.arange(3), y_s, 230.0 * np.exp(-2j * np.pi / 3 * np.arange(3)))
    row = model_parquet.source_columns(model, source)
    assert row["source_positions"] == [0, 1, 2]
    assert len(row["source_yprim_g"]) == 5  # the non-zero entries
    back = model_parquet.source_from_row(row)
    np.testing.assert_array_equal(back.nodes, source.nodes)
    np.testing.assert_array_equal(back.y_s, source.y_s)
    np.testing.assert_array_equal(back.e_v, source.e_v)
