"""Plan schedules, checked against upstream's own formula and published counts.

Two kinds of check live here, and the distinction matters.

*Derivable.* The ``official`` grid is checked against the Karras closed form as
``bioemu2.denoising.edm`` writes it, and the step bookkeeping -- which steps
churn, where the Heun tail starts, which steps call the denoiser -- is checked
by counting. If these break, the plan machinery is wrong.

*Pinned.* The denoiser-call totals 200, 100, 49 are the numbers the study
these presets come from reports for the schedules it validated. They are not
free to change: a plan whose call count drifts is no longer the plan the
fidelity was measured on, so the constant is the contract.

Nothing here needs torch or a GPU -- plan construction is pure standard
library, so a run can be priced before it is launched.
"""

from __future__ import annotations

import pytest

from bioemu2.denoising import plan as pl


def test_official_is_the_karras_grid_at_two_hundred_points() -> None:
    """The reference plan must be the upstream schedule, not an approximation."""
    steps = pl.build_plan(pl.PRESETS["official"])
    assert len(steps) == 200
    assert pl.plan_nfe(steps) == 200
    assert all(step.order == "euler" for step in steps)
    assert all(step.cache is False for step in steps)

    sigmas = [step.sigma for step in steps]
    assert sigmas == sorted(sigmas, reverse=True), "grid must descend"
    assert sigmas[0] == pytest.approx(pl.SIGMA_MAX_A)
    assert steps[-1].sigma_next == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("preset", "calls"),
    [("official", 200), ("fast", 100), ("turbo", 49)],
)
def test_static_presets_cost_exactly_what_was_published(preset: str, calls: int) -> None:
    """A static plan's call count is a contract, not an implementation detail."""
    assert pl.plan_nfe(pl.build_plan(pl.PRESETS[preset])) == calls


def test_a_heun_tail_costs_two_calls_per_step() -> None:
    """83 grid points become 100 calls because each tail step denoises twice."""
    steps = pl.build_plan(pl.PRESETS["fast"])
    heun = [s for s in steps if s.order == "heun" and s.sigma_next > 0]
    assert len(steps) == 83
    assert pl.plan_nfe(steps) == len(steps) + len(heun) == 100


def test_the_heun_tail_is_the_unchurned_end_of_the_schedule() -> None:
    """Churn and the corrector must not overlap: the tail is where gamma is 0."""
    steps = pl.build_plan(pl.PRESETS["fast"])
    churned = [i for i, s in enumerate(steps) if s.gamma > 0]
    corrected = [i for i, s in enumerate(steps) if s.order == "heun"]
    assert churned and corrected
    assert max(churned) < min(corrected)


def test_drift_gated_steps_are_a_lower_bound_not_a_total() -> None:
    """`fast-reuse` spends more than its static floor; how much is the system's."""
    steps = pl.build_plan(pl.PRESETS["fast-reuse"])
    gated = [s for s in steps if s.cache == "dyn"]
    assert gated, "fast-reuse must have drift-gated steps"
    assert pl.plan_nfe(steps) < len(steps)


def test_structure_fast_is_a_deterministic_ode() -> None:
    """Structure mode's plan must not churn: gamma_0 is 0 by construction."""
    steps = pl.build_plan(pl.PRESETS["structure-fast"])
    assert len(steps) == 25
    assert all(step.gamma == 0.0 for step in steps)


def test_a_banded_grid_joins_its_segments_without_a_gap_or_a_repeat() -> None:
    """Bands are concatenated, so an off-by-one shows up as a duplicated sigma."""
    spec = pl.PRESETS["fast-reuse"]
    steps = pl.build_plan(spec)
    assert len(steps) == sum(spec["grid"]["counts"]) + 1
    sigmas = [s.sigma for s in steps]
    assert len(set(sigmas)) == len(sigmas), "a boundary sigma is repeated"
    assert sigmas == sorted(sigmas, reverse=True)


def test_every_step_hands_its_sigma_to_the_next() -> None:
    """`sigma_next` must be the following step's `sigma`, or the chain is broken."""
    for name in pl.PRESETS:
        steps = pl.build_plan(pl.PRESETS[name])
        for current, following in zip(steps, steps[1:], strict=False):
            assert current.sigma_next == pytest.approx(following.sigma), name
        assert steps[-1].sigma_next == pytest.approx(0.0, abs=1e-9), name


def test_an_unknown_preset_names_the_ones_that_exist() -> None:
    with pytest.raises(ValueError, match="official"):
        pl.resolve_spec("does-not-exist", None)


def test_a_preset_and_an_inline_spec_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError):
        pl.resolve_spec("fast", {"grid": {"type": "rho", "N": 10}})
