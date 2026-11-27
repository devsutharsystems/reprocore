"""Scheduled, exact-budget column-isotropic projected AdamW on CPU."""

import itertools
import json
import math
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, fields

import torch
from torch import Tensor, nn
from torch.optim import AdamW

from reprocore.training.config import TrainingConfig

from .checkpoint import same_state, tensor_sha256
from .dynamic_allocation import (
    GRAM_TOLERANCE,
    BasisOverlap,
    MatrixSpec,
    SelectedState,
    StateAction,
    TransitionKind,
    account_state,
    basis_overlap,
    classify_transition,
    common_parameter_bytes,
    new_reset_state,
    partition_trainable_parameters,
    selected_matrix_bytes,
    selected_update_required,
    validate_basis,
    validate_proposal,
)
from .fixed_subspace import (
    ColumnIsotropicProjectedAdamW,
    adamw_options,
    adamw_tensors,
    restore_adamw,
)

FORMAT = "reprocore.dynamic_column_isotropic.v1"
COMMON_FORMAT = "reprocore.cpu_adamw.fp32.v1"
RESEARCH_REFRESH_STEPS = (20, 40, 60)
_STATE_FIELDS = tuple(field.name for field in fields(SelectedState))


def _tensors(state: SelectedState) -> dict[str, Tensor]:
    return {key: getattr(state, key) for key in _STATE_FIELDS}


def _disjoint(tensors: Iterable[Tensor]) -> None:
    """Reject overlapping backing storage, including distinct Parameter views."""
    ranges = []
    for tensor in tensors:
        storage = tensor.untyped_storage()
        if storage.nbytes():
            ranges.append((storage.data_ptr(), storage.data_ptr() + storage.nbytes()))
    ranges.sort()
    if any(left[1] > right[0] for left, right in itertools.pairwise(ranges)):
        raise ValueError("unexpected overlapping tensor storage")


def _steps(steps, *, minimum):
    steps = tuple(steps)
    if any(type(step) is not int or step < minimum for step in steps) or any(
        left >= right for left, right in itertools.pairwise(steps)
    ):
        raise ValueError("schedule must contain strictly increasing integer steps")
    return steps


def _is_digest(value):
    return (
        type(value) is str
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _json_record(value):
    """Copy scalar diagnostics and reject tensors, invalid floats and custom objects."""
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))


class DynamicColumnIsotropicProjectedAdamW:
    """Own a canonical matrix partition and an exact reserved tensor budget.

    Supply MatrixSpecs with canonical names, bounds and model shapes, and an
    initial basis per name. Settings use the historical selected and common
    AdamW options. All parameters in the trainable partition must be CPU FP32.
    """

    # Keep the exact FP32 arithmetic (including lerp/addmm) in one place.
    _direction = ColumnIsotropicProjectedAdamW._direction
    _update_second = staticmethod(ColumnIsotropicProjectedAdamW._update_second)

    def __init__(
        self,
        model: nn.Module,
        matrices: Iterable[MatrixSpec],
        bases: Mapping[str, Tensor],
        settings: TrainingConfig,
        *,
        budget_bytes: int,
        tail_scale: float,
        refresh_steps: Iterable[int] = RESEARCH_REFRESH_STEPS,
    ):
        matrices = tuple(matrices)
        self._specs = {
            spec.name: spec for spec in sorted(matrices, key=lambda s: s.name)
        }
        self._selected, self._common = partition_trainable_parameters(
            model, (spec.name for spec in matrices)
        )
        if not self._specs or self._specs.keys() != self._selected.keys():
            raise ValueError("MatrixSpecs must use canonical selected names")
        if self._specs.keys() != bases.keys():
            raise ValueError("initial bases must cover the canonical selected names")
        for name, spec in self._specs.items():
            if self._selected[name].shape != (spec.rows, spec.columns):
                raise ValueError(f"MatrixSpec shape differs for {name}")
        # Allocation is lexicographic. Update and common group order follow
        # the model enumeration, exactly as in the fixed optimizer.
        self._selected = {
            name: p for name, p in model.named_parameters() if name in self._selected
        }
        self._common = {
            name: p for name, p in model.named_parameters() if name in self._common
        }
        self._parameters = self._selected | self._common
        _disjoint(self._parameters.values())
        self._common_elements = {name: p.numel() for name, p in self._common.items()}
        self._options = adamw_options(settings)
        if (
            type(tail_scale) not in (int, float)
            or not math.isfinite(tail_scale)
            or tail_scale < 0
        ):
            raise ValueError("tail_scale must be finite and nonnegative")
        self._tail_scale = float(tail_scale)
        self._budget_bytes = budget_bytes
        self._refresh_steps = _steps(refresh_steps, minimum=1)
        self._completed = 0
        self._history = ()
        self._busy = False
        self._failed = False
        self._adamw = self._new_adamw()
        self._state = {}
        for name, spec in self._specs.items():
            basis = bases[name]
            validate_basis(basis, rows=spec.rows)
            spec.validate_rank(basis.size(1))
            self._state[name] = new_reset_state(basis, columns=spec.columns)
        self._validate(
            self.ranks, self._state, self._adamw, dict.fromkeys(self._specs, 0)
        )
        self._initial = self._basis_records()

    def _new_adamw(self):
        if self._common and torch.get_default_dtype() == torch.float64:
            raise ValueError("CPU AdamW requires FP32 scalar step counters")
        return AdamW(self._common.values(), **self._options) if self._common else None

    @property
    def model_parameters(self):
        """Canonical live parameters in selected/common update order."""
        return self._parameters.copy()

    @property
    def matrices(self) -> tuple[MatrixSpec, ...]:
        return tuple(self._specs.values())

    @property
    def budget_bytes(self) -> int:
        return self._budget_bytes

    @property
    def ranks(self) -> dict[str, int]:
        return {name: state.basis.size(1) for name, state in self._state.items()}

    @property
    def bases(self) -> dict[str, Tensor]:
        """Return copies of the active basis tensors."""
        return {name: state.basis.clone() for name, state in self._state.items()}

    @property
    def completed_updates(self) -> int:
        return self._completed

    @property
    def refresh_steps(self) -> tuple[int, ...]:
        return self._refresh_steps

    @property
    def refresh_cursor(self) -> int:
        return len(self._history)

    @property
    def next_refresh_step(self) -> int | None:
        return next(iter(self._refresh_steps[self.refresh_cursor :]), None)

    @property
    def refresh_history(self) -> tuple[dict, ...]:
        return deepcopy(self._history)

    def _basis_records(self):
        return {
            name: {"rank": state.basis.size(1), "sha256": tensor_sha256(state.basis)}
            for name, state in self._state.items()
        }

    def _common_state(self, adamw):
        return adamw_tensors(adamw, self._common) if adamw is not None else {}

    def _validate(self, ranks, states, adamw, max_ages, *, completed=None):
        completed = self._completed if completed is None else completed
        common_state = self._common_state(adamw)
        ledger = validate_proposal(
            self.matrices,
            ranks,
            states,
            common_elements=self._common_elements,
            initialized_common=common_state,
            budget_bytes=self.budget_bytes,
            max_ages=max_ages,
        )
        all_states = [*(_tensors(s) for s in states.values()), *common_state.values()]
        for name, state in common_state.items():
            _validate_common_tensors(state, self._common[name], completed, name)
        _disjoint(
            [*self._parameters.values(), *(t for s in all_states for t in s.values())]
        )
        return ledger

    def memory(self) -> dict:
        """Reconcile measured tensor storage with the reserved and live ledgers."""
        common = self._common_state(self._adamw)
        ledger = account_state(
            self.matrices,
            self.ranks,
            common_elements=self._common_elements,
            initialized_common=common,
        )
        selected = {name: _tensors(state) for name, state in self._state.items()}
        _disjoint(
            t
            for state in (*selected.values(), *common.values())
            for t in state.values()
        )
        inventory = {}
        for path, states, expected in (
            ("selected", selected, ledger.selected_bytes),
            ("common", common, ledger.common_live_bytes),
        ):
            measured = 0
            for name, state in states.items():
                tensors = {}
                for key, tensor in state.items():
                    size = tensor.numel() * tensor.element_size()
                    storage = tensor.untyped_storage().nbytes()
                    if size != storage or tensor.storage_offset():
                        raise ValueError(f"unexpected backing storage for {name}.{key}")
                    tensors[key] = {
                        "shape": list(tensor.shape),
                        "dtype": str(tensor.dtype),
                        "bytes": size,
                        "storage_bytes": storage,
                    }
                    measured += storage
                inventory[name] = {"path": path, "tensors": tensors}
            if measured != expected:
                raise ValueError(
                    f"{path} optimizer storage differs from the exact byte ledger"
                )
        if ledger.reserved_bytes != self.budget_bytes:
            raise ValueError("optimizer storage differs from the exact byte ledger")
        return {
            **asdict(ledger),
            "selected_bytes": ledger.selected_bytes,
            "reserved_bytes": ledger.reserved_bytes,
            "live_bytes": ledger.live_bytes,
            "parameters": inventory,
        }

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        for weight in self._parameters.values():
            if set_to_none:
                weight.grad = None
            elif weight.grad is not None:
                weight.grad.detach_().zero_()

    def _require_idle(self):
        if self._busy or self._failed:
            raise RuntimeError(
                "optimizer is active or an update failed; recover a sealed snapshot"
            )

    @torch.no_grad()
    def step(self) -> None:
        """Use the supplied (normally already clipped) gradients for one update."""
        self._require_idle()
        if self.next_refresh_step == self._completed:
            raise ValueError("pending scheduled refresh must be completed before step")
        if self._common and torch.get_default_dtype() == torch.float64:
            raise ValueError("CPU AdamW requires FP32 scalar step counters")
        for name, p in self._parameters.items():
            grad = p.grad
            if grad is None:
                continue
            if (
                grad.layout != torch.strided
                or grad.shape != p.shape
                or grad.dtype != torch.float32
                or grad.device.type != "cpu"
            ):
                raise ValueError(f"invalid dense CPU FP32 gradient for {name}")
            if not torch.isfinite(grad).all():
                raise FloatingPointError(f"nonfinite gradient for {name}")
        lr = self._options["lr"]
        beta1, beta2 = self._options["betas"]
        eps = self._options["eps"]
        decay = 1 - lr * self._options["weight_decay"]
        self._busy = True
        try:
            with torch.autocast(device_type="cpu", enabled=False):
                for name, p in self._selected.items():
                    if not selected_update_required(p.grad):
                        continue
                    state = self._state[name]
                    direction = self._direction(
                        p.grad, _tensors(state), beta1, beta2, eps
                    )
                    _finite_tensors((direction, state.exp_avg, state.exp_avg_sq), name)
                    p.mul_(decay).add_(direction, alpha=-lr)
                if self._adamw is not None:
                    self._adamw.step()
            _finite_tensors(self._parameters.values(), "model")
            for name, state in self._common_state(self._adamw).items():
                _finite_tensors(state.values(), name)
            self._completed += 1
        except BaseException:
            self._failed = True
            raise
        finally:
            self._busy = False

    @torch.no_grad()
    def refresh(
        self,
        completed_step: int,
        ranks: Mapping[str, int],
        bases: Mapping[str, Tensor],
        *,
        diagnostics: dict | None = None,
    ) -> dict:
        """Install a complete owned candidate proposal at the pending boundary."""
        self._require_idle()
        if (
            type(completed_step) is not int
            or completed_step != self._completed
            or completed_step != self.next_refresh_step
        ):
            raise ValueError("unexpected, stale or duplicate refresh boundary")
        if any(p.grad is not None for p in self._parameters.values()):
            raise ValueError("clear training gradients before refresh")
        self._busy = True
        try:
            staged, record = self._prepare_refresh(
                completed_step, ranks, bases, diagnostics
            )
            result = deepcopy(record)
            history = (*self._history, record)
            self._state, self._history = staged, history
        finally:
            self._busy = False
        return result

    def _prepare_refresh(self, step, ranks, bases, diagnostics):
        if ranks.keys() != self._specs.keys() or bases.keys() != self._specs.keys():
            raise ValueError("refresh must cover the canonical selected parameter set")
        for name, spec in self._specs.items():
            spec.validate_rank(ranks[name])
            validate_basis(
                bases[name], rows=spec.rows, rank=ranks[name], require_owned=True
            )
        common = self._common_state(self._adamw)
        _disjoint(
            [
                *bases.values(),
                *self._parameters.values(),
                *(
                    t
                    for state in self._state.values()
                    for t in _tensors(state).values()
                ),
                *(t for state in common.values() for t in state.values()),
            ]
        )
        before = self.memory()
        staged, rows = {}, {}
        allocated = 0
        for name, spec in self._specs.items():
            old = self._state[name]
            candidate = bases[name]
            decision = classify_transition(old.basis, candidate)
            if decision.action is StateAction.PRESERVE:
                staged[name] = old
            else:
                staged[name] = new_reset_state(candidate, columns=spec.columns)
                allocated += selected_matrix_bytes(spec, ranks[name])
            new = staged[name]
            overlap = decision.overlap
            if old.exp_avg.count_nonzero():
                overlap = basis_overlap(old.basis, new.basis, old_moment=old.exp_avg)
            rows[name] = {
                **asdict(overlap),
                "kind": decision.kind.value,
                "action": decision.action.value,
                "old_sha256": tensor_sha256(old.basis),
                "new_sha256": tensor_sha256(new.basis),
                "old_age": old.step.item(),
                "new_age": new.step.item(),
                "selected_bytes": selected_matrix_bytes(spec, ranks[name]),
            }
        ledger = self._validate(
            ranks,
            staged,
            self._adamw,
            self._age_bounds(step, self._history),
        )
        if ledger.live_bytes != before["live_bytes"]:
            raise ValueError(
                "refresh changed the initialized common or total live bytes"
            )
        return staged, {
            "step": step,
            "matrices": rows,
            "diagnostics": _json_record(diagnostics if diagnostics is not None else {}),
            "selected_bytes": ledger.selected_bytes,
            "additional_staged_selected_bytes": allocated,
        }

    def _metadata(self):
        return {
            "format": FORMAT,
            "common_format": COMMON_FORMAT,
            "selected_names": tuple(self._selected),
            "common_names": tuple(self._common),
            "matrices": tuple(asdict(spec) for spec in self.matrices),
            "options": self._options.copy(),
            "tail_scale": self._tail_scale,
            "budget_bytes": self.budget_bytes,
            "refresh_steps": self._refresh_steps,
        }

    def state_dict(self) -> dict:
        """Return an owned snapshot of optimizer tensors and history."""
        self._require_idle()
        return {
            **self._metadata(),
            "ranks": self.ranks,
            "selected": {
                name: {key: t.clone() for key, t in _tensors(state).items()}
                for name, state in self._state.items()
            },
            "common": deepcopy(self._adamw.state_dict())
            if self._adamw is not None
            else None,
            "completed_updates": self._completed,
            "refresh_cursor": self.refresh_cursor,
            "history": self.refresh_history,
            "initial_bases": deepcopy(self._initial),
        }

    def load_state_dict(self, state: dict) -> None:
        """Stage all state, allowing saved current ranks and bases to differ."""
        self._require_idle()
        try:
            staged = self._stage_load(state)
        except (
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            OverflowError,
        ) as exc:
            raise ValueError(f"invalid dynamic optimizer state: {exc}") from exc
        self._state, self._adamw, self._completed, self._history, self._initial = staged

    def _stage_load(self, saved):
        metadata = self._metadata()
        fields = {
            "ranks",
            "selected",
            "common",
            "completed_updates",
            "refresh_cursor",
            "history",
            "initial_bases",
        }
        if (
            type(saved) is not dict
            or saved.keys() != metadata.keys() | fields
            or not same_state({k: saved[k] for k in metadata}, metadata)
        ):
            raise ValueError("dynamic optimizer format, settings or partition differ")
        step = saved["completed_updates"]
        if type(step) is not int or not 0 <= step < 2**63:
            raise ValueError("invalid completed update count")
        if tuple(saved["selected"]) != tuple(self._specs):
            raise ValueError("invalid canonical selected state order")
        states = {
            name: SelectedState(**state) for name, state in saved["selected"].items()
        }
        common = saved["common"]
        adamw = self._new_adamw()
        if adamw is None:
            if common is not None:
                raise ValueError("unexpected common AdamW state")
            common_tensors = []
        else:
            if type(common) is not dict or common.keys() != {"param_groups", "state"}:
                raise ValueError("invalid common AdamW schema")
            if not same_state(
                common["param_groups"], adamw.state_dict()["param_groups"]
            ):
                raise ValueError("AdamW group settings or order differ")
            if any(type(index) is not int for index in common["state"]):
                raise ValueError("invalid common AdamW parameter ID")
            for index, (name, parameter) in enumerate(self._common.items()):
                if index in common["state"]:
                    _validate_common_tensors(
                        common["state"][index], parameter, step, name
                    )
            common_tensors = [
                t for state in common["state"].values() for t in state.values()
            ]
            restore_adamw(adamw, self._common, common)
        ranks = saved["ranks"]
        history, initial = saved["history"], saved["initial_bases"]
        max_ages = self._validate_history(
            step, saved["refresh_cursor"], history, initial, ranks, states
        )
        self._validate(ranks, states, adamw, max_ages, completed=step)
        _disjoint(
            [
                *(t for s in states.values() for t in _tensors(s).values()),
                *common_tensors,
            ]
        )
        return deepcopy(states), adamw, step, deepcopy(history), deepcopy(initial)

    def _age_bounds(self, step, history):
        ages = dict.fromkeys(self._specs, step)
        for event in history:
            for name, row in event["matrices"].items():
                if row["action"] == StateAction.RESET:
                    ages[name] = step - event["step"]
        return ages

    def _validate_history(self, step, cursor, history, initial, ranks, states):
        if (
            type(history) is not tuple
            or type(cursor) is not int
            or cursor != len(history)
            or cursor > len(self._refresh_steps)
            or (
                cursor < len(self._refresh_steps) and self._refresh_steps[cursor] < step
            )
            or tuple(initial) != tuple(self._specs)
        ):
            raise ValueError("invalid refresh cursor or initial basis record")
        previous = initial.copy()
        ages = dict.fromkeys(self._specs, 0)
        prior_step = 0
        for name, row in initial.items():
            if row.keys() != {"rank", "sha256"} or not _is_digest(row["sha256"]):
                raise ValueError("invalid initial basis record")
            self._specs[name].validate_rank(row["rank"])
        selected_bytes = self.budget_bytes - sum(
            map(common_parameter_bytes, self._common_elements.values())
        )
        if (
            sum(
                selected_matrix_bytes(self._specs[n], row["rank"])
                for n, row in initial.items()
            )
            != selected_bytes
        ):
            raise ValueError("initial ranks do not fill the exact reserved budget")
        for boundary, event in zip(self._refresh_steps, history):
            if (
                event.keys()
                != {
                    "step",
                    "matrices",
                    "diagnostics",
                    "selected_bytes",
                    "additional_staged_selected_bytes",
                }
                or type(event["step"]) is not int
                or event["step"] != boundary
                or boundary > step
                or tuple(event["matrices"]) != tuple(self._specs)
                or type(event["selected_bytes"]) is not int
                or event["selected_bytes"] != selected_bytes
                or not same_state(
                    event["diagnostics"], _json_record(event["diagnostics"])
                )
            ):
                raise ValueError("invalid refresh event")
            total = allocated = 0
            for name, row in event["matrices"].items():
                spec = self._specs[name]
                cost, reset = _validate_transition_row(
                    spec, row, previous[name], ages[name], boundary - prior_step
                )
                total += cost
                allocated += cost if reset else 0
                previous[name] = {"rank": row["new_rank"], "sha256": row["new_sha256"]}
                ages[name] = row["new_age"]
            if (
                total != selected_bytes
                or type(event["additional_staged_selected_bytes"]) is not int
                or event["additional_staged_selected_bytes"] != allocated
            ):
                raise ValueError("refresh history violates the exact budget")
            prior_step = boundary
        for name, record in previous.items():
            if record != {
                "rank": ranks[name],
                "sha256": tensor_sha256(states[name].basis),
            }:
                raise ValueError("current basis does not match refresh history")
            if states[name].step.item() < ages[name]:
                raise ValueError("selected age predates its last refresh outcome")
        return {name: age + step - prior_step for name, age in ages.items()}

    def validate_boundary(self, *, dense: bool) -> None:
        """Gate publication on a completed refresh prefix and valid live counters."""
        self._require_idle()
        if self.next_refresh_step == self._completed:
            raise ValueError("cannot seal a pending refresh boundary")
        ranks = self.ranks
        max_ages = self._validate_history(
            self._completed,
            self.refresh_cursor,
            self._history,
            self._initial,
            ranks,
            self._state,
        )
        self._validate(ranks, self._state, self._adamw, max_ages)
        if dense:
            ages = self._age_bounds(self._completed, self._history)
            for name, state in self._state.items():
                if state.step.item() != ages[name]:
                    raise ValueError(
                        f"selected age differs from dense update history for {name}"
                    )
            for event in self._history:
                older = tuple(e for e in self._history if e["step"] < event["step"])
                ages = self._age_bounds(event["step"], older)
                if any(
                    row["old_age"] != ages[name]
                    for name, row in event["matrices"].items()
                ):
                    raise ValueError("refresh age differs from dense update history")
            common = self._common_state(self._adamw)
            if self._completed and (
                common.keys() != self._common.keys()
                or any(
                    state["step"].item() != self._completed for state in common.values()
                )
            ):
                raise ValueError("common step differs from dense update history")


def _validate_common_tensors(state, parameter, completed, name):
    shapes = {"exp_avg": parameter.shape, "exp_avg_sq": parameter.shape, "step": ()}
    if type(state) is not dict or state.keys() != shapes.keys():
        raise ValueError(f"invalid common AdamW state fields for {name}")
    for key, shape in shapes.items():
        tensor = state[key]
        if (
            not isinstance(tensor, Tensor)
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tensor.dtype != torch.float32
            or tensor.shape != shape
            or tensor.storage_offset()
            or tensor.requires_grad
            or tensor.is_neg()
            or tensor._base is not None
            or tensor.untyped_storage().nbytes()
            != tensor.numel() * tensor.element_size()
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"invalid owned common AdamW tensor for {name}.{key}")
    age = state["step"].item()
    if (
        not age.is_integer()
        or not 1 <= age <= completed
        or (state["exp_avg_sq"] < 0).any()
    ):
        raise ValueError(f"invalid common AdamW moment or step for {name}")


def _finite_tensors(tensors, label):
    if any(not torch.isfinite(t).all() for t in tensors):
        raise FloatingPointError(f"nonfinite update or state for {label}")


def _validate_transition_row(spec, row, previous, previous_age, elapsed):
    expected = {field.name for field in fields(BasisOverlap)} | {
        "kind",
        "action",
        "old_sha256",
        "new_sha256",
        "old_age",
        "new_age",
        "selected_bytes",
    }
    if row.keys() != expected:
        raise ValueError("invalid refresh transition fields")
    for key in ("old_rank", "new_rank"):
        spec.validate_rank(row[key])
    old, new = row["old_rank"], row["new_rank"]
    clear = row["old_sha256"] != row["new_sha256"] or old != new
    action = StateAction.RESET if clear else StateAction.PRESERVE
    if (
        previous != {"rank": old, "sha256": row["old_sha256"]}
        or not _is_digest(row["new_sha256"])
        or row["action"] != action.value
        or type(row["old_age"]) is not int
        or not previous_age <= row["old_age"] <= previous_age + elapsed
        or type(row["new_age"]) is not int
        or row["new_age"] != (0 if clear else row["old_age"])
        or type(row["same_span"]) is not bool
    ):
        raise ValueError("invalid refresh basis or age transition")
    if new > old:
        kind = TransitionKind.RANK_INCREASE
    elif new < old:
        kind = TransitionKind.RANK_DECREASE
    elif not clear:
        kind = TransitionKind.UNCHANGED
    else:
        kind = (
            TransitionKind.SAME_SPAN
            if row["same_span"]
            else TransitionKind.SPAN_REPLACEMENT
        )
    cost = selected_matrix_bytes(spec, new)
    cosines = row["principal_cosines"]
    retained = row["retained_first_moment_fraction"]
    scalars = (
        "old_gram_error",
        "new_gram_error",
        "old_outside_new",
        "new_outside_old",
        "same_span_tolerance",
    )
    values = [row[key] for key in scalars]
    if (
        row["kind"] != kind.value
        or type(row["selected_bytes"]) is not int
        or row["selected_bytes"] != cost
        or type(cosines) is not tuple
        or len(cosines) != min(old, new)
        or not all(
            type(v) is float and math.isfinite(v) and v >= 0
            for v in (*values, *cosines, *((retained,) if retained is not None else ()))
        )
        or max(cosines) > 1
        or max(values[:2]) > GRAM_TOLERANCE
        or row["same_span"] != (old == new and max(values[2:4]) <= values[4])
    ):
        raise ValueError("invalid refresh transition diagnostics")
    return cost, clear
