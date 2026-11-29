"""Seeded fuzzing of in-place table mutations against a numpy model (RE-1).

A random table (every integer width, floats with NaN, strings, vectors, TDIM
cells, TNULL, scaled, logical and VLA columns) takes a random sequence of
``append_rows``, ``insert_rows``, ``update_rows``, ``delete_rows``,
``insert_column``, ``replace_column``, ``rename_columns`` and
``drop_columns``. A plain-numpy model applies the same edits, and after every
step the file must read back equal to the model through ``read_torch``,
``read`` and ``read_nrows``.
"""

from __future__ import annotations

import _fuzz as fuzz
import numpy as np
import pytest

import torchfits

pytestmark = pytest.mark.fuzz

KINDS = ["i16", "u16", "i32", "i64", "f32", "f64", "str", "vec", "tnull", "bool"]
KINDS += ["u8", "i8", "u32", "scaled", "tdim", "vla"]
INT = {
    "i16": np.int16,
    "u16": np.uint16,
    "i32": np.int32,
    "u32": np.uint32,
    "i64": np.int64,
    "u8": np.uint8,
    "i8": np.int8,
}


def _values(rng, kind, n):
    if kind in INT:
        info = np.iinfo(INT[kind])
        lo, hi = (-(2**62), 2**62) if kind == "i64" else (int(info.min), int(info.max))
        return rng.integers(lo, hi, size=n, dtype=INT[kind], endpoint=True)
    if kind == "f32":
        v = rng.standard_normal(n).astype(np.float32)
        v[rng.random(n) < 0.1] = np.nan
        return v
    if kind == "f64":
        return rng.standard_normal(n) * 1e3
    if kind == "str":
        chars = list("abcXY z")
        return np.array(
            [
                "".join(rng.choice(chars, size=int(rng.integers(0, 7)))).rstrip()
                for _ in range(n)
            ],
            dtype=object,
        )
    if kind == "vec":
        return rng.integers(-1000, 1000, size=(n, 3)).astype(np.int32)
    if kind == "tdim":
        return rng.standard_normal((n, 2, 3)).astype(np.float32)
    if kind == "tnull":
        return rng.integers(-5, 5, size=n).astype(np.int32)
    if kind == "scaled":  # stored int16 * 0.5 + 10, exactly representable
        return (rng.integers(-1000, 1000, size=n) * 0.5 + 10.0).astype(np.float64)
    if kind == "bool":
        return rng.random(n) < 0.5
    assert kind == "vla"
    return [
        rng.integers(-50, 50, size=int(rng.integers(0, 5))).astype(np.int32)
        for _ in range(n)
    ]


SCHEMA = {
    "tnull": {"tnull": -5},
    "scaled": {"format": "I", "bscale": 0.5, "bzero": 10.0},
    "str": {"format": "6A"},
}


def _stored(kind, phys):
    if kind == "scaled":
        return np.round((phys - 10.0) / 0.5).astype(np.int16)
    if kind == "str":
        return np.array(list(phys), dtype="<U6")
    return phys


def _fill(kind, n):
    """What an omitted column gets on append/insert."""
    if kind in ("f32", "f64"):
        return np.full(n, np.nan, dtype=np.float32 if kind == "f32" else np.float64)
    if kind == "tnull":
        return np.full(n, -5, dtype=np.int32)
    if kind == "str":
        return np.array([""] * n, dtype=object)
    if kind == "vla":
        return [np.zeros(0, np.int32) for _ in range(n)]
    if kind == "vec":
        return np.zeros((n, 3), np.int32)
    if kind == "tdim":
        return np.full((n, 2, 3), np.nan, np.float32)
    if kind == "scaled":
        return np.zeros(n)
    return np.zeros(n, dtype=bool if kind == "bool" else INT[kind])


def _cat(kind, *parts):
    if kind == "vla":
        return [x for p in parts for x in p]
    return np.concatenate([np.asarray(p) for p in parts])


def _take(kind, values, idx):
    return [values[i] for i in idx] if kind == "vla" else np.asarray(values)[idx]


def _compare(path, cols, model, tag):
    got = torchfits.table.read_torch(path, shape_cells=True)
    assert list(got.keys()) == [c for c, _ in cols], tag
    n = len(model[cols[0][0]]) if cols else 0
    for name, kind in cols:
        want = model[name]
        g = got[name]
        if kind == "vla":
            assert [np.asarray(x).tolist() for x in g] == [
                np.asarray(x).tolist() for x in want
            ], f"{tag}: {name}"
        elif kind == "str":
            arr = g.numpy()
            text = [bytes(r).decode("ascii").rstrip(" \x00") for r in arr] if n else []
            assert text == [str(s) for s in want], f"{tag}: {name}"
        else:
            gn, wn = g.numpy(), np.asarray(want)
            assert gn.shape == wn.shape, f"{tag}: {name} shape"
            if kind in ("f32", "f64", "tdim", "scaled"):
                assert np.array_equal(
                    gn.astype(np.float64), wn.astype(np.float64), equal_nan=True
                ), f"{tag}: {name}"
            elif kind == "bool":
                assert np.array_equal(gn.astype(bool), wn), f"{tag}: {name}"
            else:
                assert gn.dtype == wn.dtype, f"{tag}: {name} dtype {gn.dtype}"
                assert np.array_equal(gn, wn), f"{tag}: {name}"
    assert torchfits.table.read(path).num_rows == n, tag
    assert torchfits.read_nrows(path, 1) == n, tag


def _step(rng, path, cols, model, step):
    """One random edit, applied to the file and to the model. Returns a label."""
    n = len(model[cols[0][0]])
    op = str(
        rng.choice(
            ["append", "insert", "update", "delete", "insert_column"]
            + ["replace_column", "rename", "drop"]
        )
    )
    if op in ("append", "insert"):
        k = int(rng.integers(0, 6))
        sub = [c for c in cols if rng.random() < 0.8] or cols[:1]
        rows = {}
        for name, kind in sub:
            v = _values(rng, kind, k)
            rows[name] = list(v) if kind == "str" else v
        at = n
        if op == "append":
            torchfits.table.append_rows(path, rows)
        else:
            at = int(rng.integers(0, n + 1))
            torchfits.table.insert_rows(path, rows, row=at)
        for name, kind in cols:
            new = rows[name] if name in rows else _fill(kind, k)
            if kind == "str":
                new = np.array(list(new), dtype=object)
            old = model[name]
            model[name] = _cat(
                kind, _take(kind, old, range(at)), new, _take(kind, old, range(at, n))
            )
        return f"{op} {k} rows at {at}"
    if op == "update":
        sub = [c for c in cols if c[1] != "vla" and rng.random() < 0.7]
        if not n or not sub:
            return "noop"
        a = int(rng.integers(0, n))
        b = int(rng.integers(a + 1, n + 1))
        rows = {}
        for name, kind in sub:
            v = _values(rng, kind, b - a)
            rows[name] = list(v) if kind == "str" else v
        torchfits.table.update_rows(path, rows, (a, b))
        for name, kind in sub:
            v = np.array(model[name], dtype=object if kind == "str" else None)
            v[a:b] = np.array(rows[name], dtype=object) if kind == "str" else rows[name]
            model[name] = v
        return f"update {a}:{b}"
    if op == "delete":
        if not n:
            return "noop"
        a = int(rng.integers(0, n))
        b = int(rng.integers(a, n + 1))
        torchfits.table.delete_rows(path, (a, b))
        keep = [i for i in range(n) if not a <= i < b]
        for name, kind in cols:
            model[name] = _take(kind, model[name], keep)
        return f"delete {a}:{b}"
    if op == "insert_column":
        kind = str(rng.choice(["i16", "u16", "i32", "f32", "f64", "vec", "u8", "i8"]))
        name = f"N{step}{kind.upper()}"
        values = _values(rng, kind, n)
        at = int(rng.integers(0, len(cols) + 1))
        torchfits.table.insert_column(path, name, values, index=at)
        cols.insert(at, (name, kind))
        model[name] = values
        return f"insert_column {name} at {at}"
    if op == "replace_column":
        cands = [c for c in cols if c[1] in INT or c[1] in ("f32", "f64", "scaled")]
        cands += [c for c in cols if c[1] in ("tnull", "vec")]
        if not cands:
            return "noop"
        name, kind = cands[int(rng.integers(len(cands)))]
        values = _values(rng, kind, n)
        if kind == "tnull":  # a non-null value equal to TNULL would read as null
            values = np.where(values == -5, -4, values).astype(np.int32)
        torchfits.table.replace_column(path, name, values)
        model[name] = values
        return f"replace_column {name}"
    if op == "rename":
        i = int(rng.integers(len(cols)))
        old, kind = cols[i]
        new = f"R{step}_{old}"[:60]
        torchfits.table.rename_columns(path, {old: new})
        cols[i] = (new, kind)
        model[new] = model.pop(old)
        return f"rename {old}->{new}"
    if len(cols) < 2:
        return "noop"
    name, _ = cols.pop(int(rng.integers(len(cols))))
    torchfits.table.drop_columns(path, [name])
    model.pop(name)
    return f"drop {name}"


@pytest.mark.parametrize("seed", fuzz.seeds(10))
def test_mutation_sequences_match_a_numpy_model(tmp_path, seed):
    fuzz.check_budget("mutations")
    rng = np.random.default_rng([seed, 4])
    path = str(tmp_path / "m.fits")
    n = int(rng.integers(0, 30))
    kinds = [str(rng.choice(KINDS)) for _ in range(int(rng.integers(1, 6)))]
    if n == 0:  # a zero-row VLA column needs a schema the model cannot infer
        kinds = [k for k in kinds if k != "vla"] or ["i32"]
    cols = [(f"C{i}{k.upper()}", k) for i, k in enumerate(kinds)]
    model = {name: _values(rng, kind, n) for name, kind in cols}
    schema = {name: SCHEMA[kind] for name, kind in cols if kind in SCHEMA}
    torchfits.table.write(
        path,
        {name: _stored(kind, model[name]) for name, kind in cols},
        schema=schema or None,
    )
    log = ["write"]
    try:
        _compare(path, cols, model, "initial write")
        for step in range(int(rng.integers(3, 12))):
            log.append(_step(rng, path, cols, model, step))
            torchfits.clear_file_cache()
            _compare(path, cols, model, " -> ".join(log))
    except Exception:
        fuzz.keep(path, f"mutations-{seed}")
        raise
