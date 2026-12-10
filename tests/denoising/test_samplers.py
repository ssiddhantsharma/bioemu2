"""Behavioural tests for the public sampler classes and their configuration."""

from collections.abc import Callable
from typing import Any, get_args

import pytest
import torch

import bioemu2
from bioemu2 import cli, denoising
from bioemu2.cli import SAMPLER_PRESETS
from bioemu2.data_interface import Protein, System
from bioemu2.denoising.plan import PRESETS, build_plan
from bioemu2.denoising.samplers import (
    EDMSampler,
    FKCSampler,
    GuidedFKSampler,
    PlanSampler,
    Sampler,
)
from bioemu2.denoising.steering.potentials import (
    BondAnglePotential,
    BondLengthPotential,
    IntraChainVDWOverlapPotential,
    PolymerLocalClashPotential,
)
from bioemu2.sampling import SamplerPreset, sampler_from_preset

_PRESETS: list[tuple[str, type[Sampler], Callable[[Any], bool]]] = [
    (
        "edm_fk",
        GuidedFKSampler,
        lambda s: s.resampling_interval == 3 and len(s.potentials) > 0,
    ),
    (
        "edm_gd",
        GuidedFKSampler,
        lambda s: s.resampling_interval is None and s.num_gd_steps > 0,
    ),
    (
        "edm_fkc",
        FKCSampler,
        lambda s: s.weight_update == "guidance" and s.reheat == "sigma",
    ),
]


@pytest.mark.parametrize("overlay,expected_type,check", _PRESETS, ids=[p[0] for p in _PRESETS])
def test_steering_presets_instantiate_samplers(
    overlay: str, expected_type: type[Sampler], check: Callable[[Any], bool]
) -> None:
    """CLI steering presets select the intended algorithms and default physicality potentials."""
    sampler = cli._sampler(overlay, None)
    assert isinstance(sampler, expected_type)
    assert isinstance(sampler, GuidedFKSampler | FKCSampler)
    assert len(sampler.potentials) == 10
    assert [type(p) for p in sampler.potentials[-2:]] == [BondLengthPotential, BondAnglePotential]
    for potential in sampler.potentials[-2:]:
        assert isinstance(potential, BondLengthPotential | BondAnglePotential)
        assert potential.parameters == {
            "guidance_interval": 1,
            "guidance_weight": 0.05,
            "resampling_weight": 0.1,
        }
    assert check(sampler)


def test_default_config_is_plain_edm() -> None:
    """The default CLI sampler remains unsteered EDM."""
    sampler = cli._sampler("edm", None)
    assert isinstance(sampler, EDMSampler)
    assert sampler.num_steps == 200
    assert sampler.step_scale == 1.0
    assert not hasattr(sampler, "potentials")


def test_unknown_sampler_preset_lists_valid_choices() -> None:
    """An invalid preset reports every supported sampler name.

    The list is built from ``SamplerPreset`` rather than written out, so a
    preset added to the Literal cannot be left out of the message.
    """
    with pytest.raises(ValueError) as error:
        cli._sampler("unknown", None)
    assert str(error.value) == (
        "Unknown sampler preset: unknown. Choose from: " + ", ".join(get_args(SamplerPreset))
    )
    for preset in get_args(SamplerPreset):
        assert preset in str(error.value)


# -----------------------------------------------------------------------------
#  plan presets
# -----------------------------------------------------------------------------


_PLAN_CLI_PRESETS = [
    ("plan_fast", "fast"),
    ("plan_fast_reuse", "fast-reuse"),
    ("plan_turbo", "turbo"),
]


@pytest.mark.parametrize(
    ("overlay", "plan"), _PLAN_CLI_PRESETS, ids=[p[0] for p in _PLAN_CLI_PRESETS]
)
def test_plan_presets_are_reachable_from_the_cli(overlay: str, plan: str) -> None:
    """A sampler users cannot select is a sampler that does not exist.

    `PlanSampler` is wired through `sampler_from_preset`, which is what
    `--sampler` resolves. Importing the class in Python is not enough.
    """
    sampler = cli._sampler(overlay, None)
    assert isinstance(sampler, PlanSampler)
    assert sampler.preset == plan
    assert sampler.step_scale == 1.0
    assert sampler.num_steps > 0
    assert overlay in SAMPLER_PRESETS


def test_structure_mode_gets_the_plan_validated_at_its_step_scale() -> None:
    """Structure mode runs at step_scale 1.5, which only some plans allow."""
    sampler = sampler_from_preset("plan_structure_fast", mode="structure")
    assert isinstance(sampler, PlanSampler)
    assert sampler.preset == "structure-fast"
    assert sampler.step_scale == 1.5


@pytest.mark.parametrize("overlay", [p[0] for p in _PLAN_CLI_PRESETS])
def test_an_approximate_plan_refuses_structure_mode_rather_than_silently_rescaling(
    overlay: str,
) -> None:
    """Reuse and the Heun tail were measured at step_scale 1.0 and nowhere else."""
    with pytest.raises(ValueError, match="not validated"):
        sampler_from_preset(overlay, mode="structure")


@pytest.mark.parametrize("overlay", [p[0] for p in _PLAN_CLI_PRESETS])
def test_num_steps_is_refused_on_a_plan_instead_of_being_ignored(overlay: str) -> None:
    """A plan owns its schedule, so honouring --num-steps would misreport the run.

    The failure this guards against is silent: assigning `num_steps` on a
    `PlanSampler` would change the attribute, leave the schedule untouched,
    and produce a run whose reported step count was never what it ran.
    """
    with pytest.raises(ValueError, match="num_steps cannot be set"):
        sampler_from_preset(overlay, mode="equilibrium", num_steps=100)

    unchanged = sampler_from_preset(overlay, mode="equilibrium")
    assert unchanged.num_steps == len(build_plan(PRESETS[dict(_PLAN_CLI_PRESETS)[overlay]]))


def test_official_is_not_offered_twice_under_two_names() -> None:
    """`official` is bit-identical to `edm`, so the CLI exposes only `edm`."""
    assert "plan_official" not in SAMPLER_PRESETS
    assert PlanSampler(preset="official").nfe == 200


def test_what_a_multi_batch_run_spent_is_the_mean_over_its_batches() -> None:
    """A drift-gated plan decides per batch, so `last_nfe` is not the run's cost.

    Sampling n structures in several batches spends a different number of
    calls in each. Reading `last_nfe` as the run's figure reports whatever
    the final batch happened to do and discards the rest.
    """
    sampler = PlanSampler(preset="fast-reuse")
    assert sampler.mean_nfe is None  # nothing has run yet
    assert sampler.n_batches == 0

    for spent in (44, 62, 55, 44):
        sampler.last_nfe = spent
        sampler.total_nfe += spent
        sampler.n_batches += 1

    assert sampler.n_batches == 4
    assert sampler.total_nfe == 205
    assert sampler.mean_nfe == pytest.approx(51.25)
    assert sampler.last_nfe == 44  # the final batch alone, 7.25 calls off the mean


@pytest.mark.parametrize(
    ("sampler_type", "preset"),
    [(GuidedFKSampler, "edm_fk"), (FKCSampler, "edm_fkc")],
)
def test_cli_and_python_default_potentials_have_matching_energies_and_gradients(
    sampler_type: type[GuidedFKSampler] | type[FKCSampler], preset: str
) -> None:
    """CLI and Python defaults produce identical physicality penalties and steering gradients."""
    system = System(entities=[Protein(sequence="AAA", asym_ids=["A", "B"])])
    coords = torch.randn(
        2, system.topology.n_atoms, 3, generator=torch.Generator().manual_seed(42)
    ).requires_grad_()
    python_sampler = sampler_type()
    cli_sampler = cli._sampler(preset, None)
    assert isinstance(cli_sampler, GuidedFKSampler | FKCSampler)
    energies = []
    gradients = []
    for sampler in (python_sampler, cli_sampler):
        for potential in sampler.potentials:
            potential.prepare(system)
        energy = torch.stack([potential(coords, t=0.0) for potential in sampler.potentials])
        energies.append(energy)
        gradients.append(torch.autograd.grad(energy.sum(), coords)[0])

    assert energies[0].sum() > 0
    assert gradients[0].abs().sum() > 0
    torch.testing.assert_close(energies[0], energies[1])
    torch.testing.assert_close(gradients[0], gradients[1])


@pytest.mark.parametrize("sampler_type", [GuidedFKSampler, FKCSampler])
@pytest.mark.parametrize(
    "potential_type",
    [
        BondLengthPotential,
        BondAnglePotential,
        IntraChainVDWOverlapPotential,
        PolymerLocalClashPotential,
    ],
)
def test_default_potentials_keep_separate_prepared_state(
    sampler_type: type[GuidedFKSampler] | type[FKCSampler],
    potential_type: (
        type[BondLengthPotential]
        | type[BondAnglePotential]
        | type[IntraChainVDWOverlapPotential]
        | type[PolymerLocalClashPotential]
    ),
) -> None:
    """Preparing a second sampler for another system cannot alter the first sampler's energies."""
    first, second = sampler_type(), sampler_type()
    first_system = System(entities=[Protein(sequence="AAA", asym_ids=["A"])])
    second_system = System(entities=[Protein(sequence="AA", asym_ids=["A"])])
    first_potential = next(p for p in first.potentials if isinstance(p, potential_type))
    second_potential = next(p for p in second.potentials if isinstance(p, potential_type))
    first_potential.prepare(first_system)
    coords = torch.randn(
        1, first_system.topology.n_atoms, 3, generator=torch.Generator().manual_seed(42)
    )
    expected = first_potential(coords, t=0.0)
    assert expected.item() > 0

    second_potential.prepare(second_system)
    torch.testing.assert_close(first_potential(coords, t=0.0), expected)


@pytest.mark.parametrize("t", [0.4, 0.41, 0.6, 0.61])
@pytest.mark.parametrize(
    "potential_type", [IntraChainVDWOverlapPotential, PolymerLocalClashPotential]
)
def test_default_polymer_sterics_apply_scheduled_weights(potential_type, t) -> None:
    """Test that default steric energies and gradients receive the expected weights at each time."""
    system = System(entities=[Protein(sequence="AAA", asym_ids="A")])
    coords = torch.randn(
        2, system.topology.n_atoms, 3, generator=torch.Generator().manual_seed(42)
    ).requires_grad_()
    potential = next(p for p in GuidedFKSampler().potentials if isinstance(p, potential_type))
    is_intrachain = potential_type is IntraChainVDWOverlapPotential
    direct = potential_type(
        parameters={"buffer": 0.225} if is_intrachain else {"minimum_distance": 2.0}
    )
    potential.prepare(system)
    direct.prepare(system)
    energy = potential(coords, t=t)
    reference_energy = direct(coords, t=t)
    gradient = torch.autograd.grad(energy.sum(), coords)[0]
    reference_gradient = torch.autograd.grad(reference_energy.sum(), coords)[0]
    assert reference_energy.sum() > 0
    assert reference_gradient.abs().sum() > 0
    torch.testing.assert_close(energy, reference_energy)
    torch.testing.assert_close(gradient, reference_gradient)
    parameters = potential.compute_parameters(t)
    assert parameters["guidance_interval"] == (5 if is_intrachain else 1)
    torch.testing.assert_close(
        parameters["guidance_weight"] * gradient,
        (0.125 if t <= 0.4 else 0.0) * reference_gradient,
    )
    resampling_weight = (0.01 if t <= 0.6 else 0.0) if is_intrachain else 0.1
    torch.testing.assert_close(
        parameters["resampling_weight"] * energy, resampling_weight * reference_energy
    )


def test_samplers_are_public() -> None:
    """Sampler classes are available through both public import paths."""
    for name in ("Sampler", "EDMSampler", "GuidedFKSampler", "FKCSampler"):
        assert getattr(bioemu2, name) is getattr(denoising, name)
