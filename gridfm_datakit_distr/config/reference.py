"""Reference doc of the generation config, generated from the models.

    uv run python -m gridfm_datakit_distr.config.reference > docs/manual/config.md

A test keeps ``docs/manual/config.md`` equal to :func:`reference_markdown`.
"""

from __future__ import annotations

import inspect
import json
import types
from typing import Any, Literal, Union, get_args, get_origin

import annotated_types as at
from pydantic import BaseModel
from pydantic.fields import FieldInfo
from pydantic_core import PydanticUndefined

from gridfm_datakit_distr.config.schema import DocType, GenerationConfig, SpecRange
from gridfm_datakit_distr.config.value_spec import ValueSpec

_INTRO = """\
# Configuration reference

<!-- Generated from `config/schema.py` by
     `uv run python -m gridfm_datakit_distr.config.reference > docs/manual/config.md`;
     do not edit. -->

A generation config is one YAML file that describes one dataset. This page lists every key with
its type, range, default and effect, generated from the models that validate it.

## Overview

The sections follow the order in which a dataset is built:

1. `networks`: select catalog networks, or local OpenDSS circuits (`networks.custom`), and
   normalise their models ([Networks](networks.md)).
2. `loads`: where each scenario's loads come from ([Scenarios](scenarios.md#loads)).
3. `variants`, `pv`, `wind`, `storage`, `dg`: perturb each network into variants and place the
   DER units, whose output each scenario then draws ([Variants](variants.md),
   [Scenarios](scenarios.md)).
4. `scenarios`: per scenario, the source voltage and the controls' settling into a network state
   ([Scenarios](scenarios.md)); the power flow at that state is the label.
5. `opf`: optional OPF labels ([OPF labels](opf.md)). The Kron and positive-sequence views are
   computed from a dataset afterwards ([Outputs](outputs.md#7-views)).
6. `settings`: run in chunks and write ([Outputs](outputs.md)).

Four keys are required; every other key has a default:

```yaml
dataset_name: my_dataset
networks: {include: [ieee13]}
scenarios: {n_scenarios_per_variant: 100}
settings: {seed: 1}
```

- **Optional sections** (`wind`, `storage`, `dg`, `opf`, `loads.zip`, `pv.trip`,
  `pv.volt_watt`, `variants.neutral_earthing`, `variants.topology`) are off when null, their
  default, and on when given as a mapping: `dg: {}` turns dispatchable generators on with every
  default.
- **Choices** (`loads`, `pv.reactive`, `scenarios.controls`, `opf.costs`) take the keys of one
  variant, named by a tag (`provider`, `mode`, `preset`) that may be omitted for the default
  variant: `loads: {provider: network_loadshapes}`, `scenarios: {controls: {tap_jitter_steps: 1}}`.
  A key of another variant is an error.

Sample configs in `scripts/config/`:

| Config | Shows |
|---|---|
| `default.yaml` | a commented starting point; every optional key it sets is at its default |
| `ieee13_small.yaml` | the smallest power-flow dataset: IEEE 13, 8 variants of 5 scenarios |
| `ieee123.yaml` | regulators and capacitors settled per scenario; ANSI voltage limits |
| `csiro_feeder.yaml` | a four-wire LV feeder: phase reallocation, PV |
| `csiro_enwl_pf.yaml` | most keys written out |
| `edp_rural.yaml` | loads from EDP's smart-meter profiles; EN 50160 voltage limits |
| `opf_small.yaml` | OPF labels on one LV feeder in seconds |
| `opf_slice.yaml` | OPF labels on five LV feeders with PV that pushes voltages over the limit |
| `sample.yaml` | the v2.0 sample dataset: IEEE 13 and EDP rural, power-flow and OPF labels |
| `qsts_sample.yaml` | chronological power flow: two 8-minute trajectories on IEEE European LV |
| `health.yaml` | a small catalog health run: every network but `csiro_enwl/n13_f4` (fails C1) |

## Checking a config

`gridfm_datakit_distr generate <config> --dry-run` validates the config, loads its networks (they
must be fetched) and prints the counts of scenarios, work units, nodes and customers; it writes
nothing. An invalid config stops it with exit code 2 and every problem listed
at once, one line each: `<dotted.path>: <reason>` (list items as `[i]`). In Python,
`gridfm_datakit_distr.config.load_config(path)` runs the same config checks without the network
cache.

- Unknown keys are errors; a missing key takes its default.
- Types are not coerced: `"1"` is not a number, `true` is not an integer (an integer is a valid
  number); `.inf` and `.nan` are refused.
- A number with an exponent is a float, as in YAML 1.2 (`1e-10`, `1.0e3`); a duplicated key is an
  error.
- Units are SI unless the key's name says otherwise (`_pu`, `kwp` in kW).

**Dataset identity.** The dataset's `manifest.json` stores the resolved config, every default
filled in; its `config_hash` covers every key except `settings.data_dir`, `num_processes` and
`overwrite`. When `generate` resumes, refuses or overwrites a dataset:
[Command-line reference](cli.md#generate).

## Value specs

A key of type *value spec* takes a number or a distribution, drawn anew each time its description
says (per variant, per scenario, per unit):

- `0.5`: always 0.5.
- `{distribution: uniform, low: 0.9, high: 1.1}`: uniform on [low, high); low < high.
- `{distribution: log_uniform, low: 0.5, high: 2.0}`: `exp(u)` with `u` uniform on
  [ln low, ln high), median `sqrt(low · high)`; 0 < low < high.
- `{distribution: normal, mean: 1.0, std: 0.05, min: 0.9, max: 1.1}`: normal truncated to
  [min, max], each bound optional; std > 0; out-of-range draws are redrawn, never clipped.
- `{distribution: choice, values: [1, 5, 20], weights: [2, 1, 1]}`: one of `values` (numbers),
  with probabilities proportional to `weights` (non-negative, positive sum; default: equal).

The range in the Type column holds for every value a spec can draw. Under a lower bound, a fixed
number, a (log-)uniform's `low` or any choice below it is an error, while a normal is truncated
at it. Under an upper bound, the largest possible draw must respect it: a (log-)uniform's `high`,
the largest choice, the end of a normal. A normal's unbounded side ends 6 std beyond its mean
(or beyond its other bound, when that is further out), so under an upper bound it needs a `max`
unless mean + 6 std fits; a `[min, max]` outside mean ± 6 std is an error.
"""


def reference_markdown() -> str:
    """The reference doc: one table per section of :class:`GenerationConfig`."""
    out = [_INTRO]
    _section(GenerationConfig, "", out)
    return "\n".join(out).rstrip() + "\n"


def _section(
    model: type[BaseModel],
    path: str,
    out: list[str],
    title: str = "",
    tag: str = "",
    note: str = "",
    shared: frozenset[str] = frozenset(),
) -> None:
    """``model``'s heading, docstring (and ``note``) and table, then its subsections; ``tag``: the
    key naming the variant of a choice, in ``title`` rather than in the table; ``shared``: the
    subsections every variant of the choice has, written once after them."""
    rows: list[str] = []
    children: list[tuple[str, FieldInfo, list[type[BaseModel]]]] = []
    for name, field in model.model_fields.items():
        dotted = f"{path}.{name}" if path else name
        if name == tag or name in shared:
            continue
        if members := _models(field.annotation):
            listed = get_origin(field.annotation) is list  # its keys: `<dotted>[].<key>`
            children.append((dotted + "[]" * listed, field, members))
            continue
        rows.append(
            f"| `{dotted}` | {_type(field)} | {_default(field)} | {field.description or ''} |"
        )
    level = "#" * (2 + path.count(".") + bool(tag))  # nested sections nest in the page's toc
    out += [f"{level} {title or (f'`{path}`' if path else 'Top level')}", ""]
    out += [inspect.cleandoc(model.__doc__ or "") + note, ""]
    if rows:
        out += ["| Key | Type | Default | Description |", "|---|---|---|---|", *rows, ""]
    for dotted, field, members in children:
        key = field.discriminator
        if not isinstance(key, str):
            optional = " Optional: off when null (the default)."
            _section(members[0], dotted, out, note=optional if _nullable(field.annotation) else "")
            continue
        common = {  # the same optional section under every variant, written once after them
            name
            for name, f in members[0].model_fields.items()
            if _models(f.annotation)
            and all(name in m.model_fields and m.model_fields[name].annotation == f.annotation
                    for m in members[1:])
        }  # fmt: skip
        if field.default is PydanticUndefined:
            # A required choice: the default tag comes from the _tag_default validator, which
            # fills in the first member's tag when omitted. Read it from the members.
            tag_default = next(
                (
                    str(get_args(m.model_fields[key].annotation)[0])
                    for m in members
                    if get_args(m.model_fields[key].annotation)
                ),
                "?",
            )
            default_note = f" (default `{tag_default}` when omitted)"
        else:
            default_note = f" (default `{getattr(field.default, key)}`)"
        out += [
            f"{'#' * (2 + dotted.count('.'))} `{dotted}`",
            "",
            f"{field.description} One of the following, by `{key}`{default_note}.",
            "",
        ]
        for member in members:
            (value,) = get_args(member.model_fields[key].annotation)
            title = f"`{dotted}` with `{key}: {value}`"
            _section(member, dotted, out, title=title, tag=key, shared=frozenset(common))
        for name in (n for n in members[0].model_fields if n in common):
            f = members[0].model_fields[name]
            optional = " Optional: off when null (the default)." if _nullable(f.annotation) else ""
            note = f" With any `{key}`.{optional}"
            _section(_models(f.annotation)[0], f"{dotted}.{name}", out, note=note)


def _models(annotation: Any) -> list[type[BaseModel]]:
    """The models of a section, several for a choice, one for a list of them; none for a value."""
    if get_origin(annotation) is list:
        (annotation,) = get_args(annotation)
    union = get_origin(annotation) in (Union, types.UnionType)
    args = get_args(annotation) if union else (annotation,)
    return [a for a in args if inspect.isclass(a) and issubclass(a, BaseModel)]


def _type(field: FieldInfo) -> str:
    nullable = _nullable(field.annotation)
    metadata = list(field.metadata)
    if nullable:  # an Annotated member of a union keeps its metadata
        for arg in get_args(field.annotation):
            metadata += _unwrap(arg)[1]
    for meta in metadata:
        if isinstance(meta, DocType):
            return meta.text
        if isinstance(meta, SpecRange):
            return f"{_spec_range(meta)} or null" if nullable else _spec_range(meta)
    return _describe(field.annotation, metadata)


def _spec_range(spec_range: SpecRange) -> str:
    parts = []
    if spec_range.floor is not None:
        parts.append(f"{'>' if spec_range.floor.strict else '≥'} {spec_range.floor.bound:g}")
    if spec_range.ceiling is not None:
        parts.append(f"≤ {spec_range.ceiling:g}")
    return "value spec" + (", " + " and ".join(parts) if parts else "")


def _nullable(annotation: Any) -> bool:
    return get_origin(annotation) in (Union, types.UnionType) and type(None) in get_args(annotation)


def _unwrap(annotation: Any) -> tuple[Any, list[Any]]:
    """The type inside ``Annotated`` and its metadata (constraints of ``Field`` included)."""
    if not hasattr(annotation, "__metadata__"):
        return annotation, []
    metadata: list[Any] = []
    for meta in annotation.__metadata__:
        metadata += meta.metadata if isinstance(meta, FieldInfo) else [meta]
    return get_args(annotation)[0], metadata


def _describe(annotation: Any, metadata: list[Any]) -> str:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        parts = []
        for arg in args:
            base, inner = _unwrap(arg)
            parts.append(_describe(base, metadata + inner))
        text = " or ".join(parts)
        return f"{text} or null" if len(args) < len(get_args(annotation)) else text
    if origin is Literal:
        return "one of " + ", ".join(f"`{v}`" for v in get_args(annotation))
    if origin is list:
        (item,) = get_args(annotation)
        base, inner = _unwrap(item)
        text = "list of " + _plural(_describe(base, []))
        each = _bounds(inner).strip()
        outer = _bounds(metadata, length=True).strip()
        return text + (f" (each {each})" if each else "") + (f", {outer}" if outer else "")
    if origin is tuple:
        t_args = get_args(annotation)
        if len(t_args) == 2 and t_args[1] is Ellipsis:
            base, _ = _unwrap(t_args[0])
            return "list of " + _plural(_describe(base, []))
        if t_args and len(set(t_args)) == 1:
            base, _ = _unwrap(t_args[0])
            return f"list of {len(t_args)} " + _plural(_describe(base, []))
        return "(" + ", ".join(_describe(_unwrap(a)[0], []) for a in t_args) + ")"
    names = {bool: "boolean", int: "integer", float: "number", str: "string"}
    return names[annotation] + _bounds(metadata)  # another type needs a DocType


def _plural(text: str) -> str:
    return {"string": "strings", "integer": "integers", "number": "numbers"}.get(text, text)


def _bounds(metadata: list[Any], *, length: bool = False) -> str:
    parts = []
    for meta in metadata:
        if isinstance(meta, at.Gt):
            parts.append(f"> {_number(meta.gt)}")
        elif isinstance(meta, at.Ge):
            parts.append(f"≥ {_number(meta.ge)}")
        elif isinstance(meta, at.Lt):
            parts.append(f"< {_number(meta.lt)}")
        elif isinstance(meta, at.Le):
            parts.append(f"≤ {_number(meta.le)}")
        elif isinstance(meta, at.MinLen):
            n = meta.min_length
            unit = "item" if length else "character"
            parts.append(f"{'at least' if length else 'of at least'} {n} {unit}{'s' * (n != 1)}")
        elif getattr(meta, "pattern", None):
            parts.append(f"matching `{meta.pattern}`")
    return " " + " and ".join(parts) if parts else ""


def _number(value: Any) -> str:
    return str(value) if isinstance(value, int) else f"{value:g}"


def _default(field: FieldInfo) -> str:
    if field.default is PydanticUndefined and field.default_factory is None:
        return "required"
    value = field.get_default(call_default_factory=True, validated_data={})
    if isinstance(value, ValueSpec):
        value = value.to_config()
    if value is None:
        return "null"
    if isinstance(value, dict):
        inner = ", ".join(f"{k}: {_scalar(v)}" for k, v in value.items())
        return f"`{{{inner}}}`"
    return f"`{_scalar(value)}`"


def _scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_scalar(v) for v in value) + "]"
    if isinstance(value, str):
        return value
    return json.dumps(value)


if __name__ == "__main__":
    print(reference_markdown(), end="")
