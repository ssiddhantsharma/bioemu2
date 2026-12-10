"""Public sampling algorithms."""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from bioemu2.biomoa.models.score_model import TrunkEmbeddings
from bioemu2.context_parallel.models.score_model import CPTrunkEmbeddings
from bioemu2.denoising.edm import edm_sampler
from bioemu2.denoising.plan import build_plan, plan_nfe, plan_sampler, resolve_spec
from bioemu2.denoising.steering.edm_fkc import Reheat, WeightUpdate, edm_fkc_sampler
from bioemu2.denoising.steering.edm_steered import edm_steered_sampler
from bioemu2.denoising.steering.feats import Tracker
from bioemu2.denoising.steering.potentials import Potential, get_default_potentials
from bioemu2.model import InferenceModel
from bioemu2.structure import BatchAllAtomStructure


def _validate_edm_scales(step_scale: float, noise_scale: float) -> None:
    if not math.isfinite(step_scale) or step_scale <= 0:
        raise ValueError("step_scale must be finite and positive.")
    if not math.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("noise_scale must be finite and nonnegative.")


@dataclass(kw_only=True)
class Sampler(ABC):
    """Sampling algorithm driving ``InferenceModel.denoise``.

    Steering samplers add a ``potentials`` field; ``EDMSampler`` has none.
    Their calls accept an optional caller-owned ``tracker`` for diagnostics.
    Steered samplers register their own metric keys and shapes; the caller
    configures output paths and batch-specific filenames. EDM ignores the tracker.
    """

    num_steps: int

    @abstractmethod
    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure: ...


@dataclass(kw_only=True)
class EDMSampler(Sampler):
    """Unsteered EDM sampler backed by ``edm_sampler``."""

    num_steps: int = 200
    step_scale: float = 1.0
    noise_scale: float = 1.0

    def __post_init__(self) -> None:
        _validate_edm_scales(self.step_scale, self.noise_scale)

    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure:
        return edm_sampler(
            batch=batch,
            score_model=score_model,
            trunk_embeddings=trunk_embeddings,
            multiplicity=batch_size,
            **vars(self),
        )


@dataclass(kw_only=True)
class PlanSampler(Sampler):
    """Unsteered sampler on a plan schedule, backed by ``plan_sampler``.

    Walks the same churned chain as ``EDMSampler`` while skipping denoiser
    calls a published A100 study found the reference ensemble does not need.
    These are approximations. They were validated on single-chain proteins up
    to 214 residues against distributional observables, and not beyond that:
    multi-chain complexes and interface observables were not covered. See
    ``docs/steering.md`` and ``bioemu2.denoising.plan``.

    Args:
        preset: A key of ``bioemu2.denoising.plan.PRESETS``: ``official``
            (200 calls, identical to ``EDMSampler``), ``fast`` (100),
            ``fast-reuse`` (45-63, size-adaptive), ``turbo`` (49) or
            ``structure-fast`` (25, structure mode). Mutually exclusive
            with ``spec``.
        spec: An inline plan specification, for sweeps.
        step_scale: Refused unless 1.0 for any plan that reuses the denoiser
            output or corrects the tail, because that is the only value those
            schedules were measured at. ``official`` and ``structure-fast``
            take any value.
        noise_scale: Churn noise scale.

    Attributes:
        last_nfe: Denoiser calls per sample on the most recent call, including
            any the drift trigger added.
        total_nfe: Denoiser calls per sample summed over every call so far.
        n_batches: Calls made so far.
        mean_nfe: ``total_nfe / n_batches``, or ``None`` before the first call.
        last_trigger_sigma: Sigma at which drift tripped, or ``None``.

    A drift-gated plan decides per batch, so sampling ``n`` structures in
    several batches spends a different number of calls in each. ``last_nfe``
    is the final batch alone; to report what a whole run cost, read
    :attr:`mean_nfe`.
    """

    num_steps: int = 0  # derived from the plan; present for the Sampler contract
    preset: str | None = "official"
    spec: dict | None = None
    step_scale: float = 1.0
    noise_scale: float = 1.0

    def __post_init__(self) -> None:
        _validate_edm_scales(self.step_scale, self.noise_scale)
        self._spec = resolve_spec(self.preset, self.spec)
        self._plan = build_plan(self._spec)
        self.num_steps = len(self._plan)
        self.last_nfe: int | None = None
        self.total_nfe: int = 0
        self.n_batches: int = 0
        self.last_trigger_sigma: float | None = None
        approximate = any(s.cache is not False or s.order != "euler" for s in self._plan)
        if self.step_scale != 1.0 and approximate:
            raise ValueError(
                f"step_scale={self.step_scale} is not validated for plan "
                f"{self.preset or 'custom'!r}: denoiser reuse and the Heun tail were "
                "measured at step_scale=1.0 only. Use preset='structure-fast' for "
                "structure mode, or preset='official' at any step scale."
            )

    @property
    def nfe(self) -> int:
        """Denoiser calls per sample; a lower bound when the plan gates on drift."""
        return plan_nfe(self._plan)

    @property
    def mean_nfe(self) -> float | None:
        """Calls per sample averaged over every batch, or ``None`` before the first."""
        if not self.n_batches:
            return None
        return self.total_nfe / self.n_batches

    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure:
        sampled, info = plan_sampler(
            batch=batch,
            score_model=score_model,
            trunk_embeddings=trunk_embeddings,
            spec=self._spec,
            step_scale=self.step_scale,
            noise_scale=self.noise_scale,
            multiplicity=batch_size,
        )
        self.last_nfe = info["nfe"]
        self.total_nfe += info["nfe"]
        self.n_batches += 1
        self.last_trigger_sigma = info["trigger_sigma"]
        return sampled


@dataclass(kw_only=True)
class GuidedFKSampler(Sampler):
    """FK particle resampling + gradient guidance, backed by ``edm_steered_sampler``.

    See ``docs/steering.md`` for more information.

    The resampling population is the current sampling batch (``batch_size``),
    optionally split into independent groups of ``resampling_group_size``.

    Args:
        potentials: Steering potentials. Defaults to the physicality potential
            set. An explicit sequence replaces that set; an empty sequence disables
            potentials.
        resampling_group_size: Particles per independent resampling group;
            ``None`` resamples the whole batch as one group.
        resampling_interval: Steps between systematic resamples. ``None``
            disables both FK weight computation and resampling (guidance only).
        num_gd_steps: Gradient-descent guidance steps on ``x0_hat`` per denoising step.
    """

    num_steps: int = 200
    step_scale: float = 1.0
    noise_scale: float = 1.0
    potentials: Sequence[Potential] = field(default_factory=get_default_potentials)
    resampling_interval: int | None = 3
    resampling_group_size: int | None = None
    fk_lambda: float = 4.0
    num_gd_steps: int = 20

    def __post_init__(self) -> None:
        _validate_edm_scales(self.step_scale, self.noise_scale)

    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure:
        return edm_steered_sampler(
            batch=batch,
            score_model=score_model,
            trunk_embeddings=trunk_embeddings,
            multiplicity=batch_size,
            tracker=tracker,
            **vars(self),
        )


@dataclass(kw_only=True)
class FKCSampler(Sampler):
    """Feynman-Kac corrector sampler backed by ``edm_fkc_sampler``.

    See ``docs/steering.md`` for more information.

    The resampling population is the current sampling batch (``batch_size``),
    optionally split into independent groups of ``resampling_group_size``.

    Args:
        potentials: Steering potentials. Defaults to the physicality potential
            set. An explicit sequence replaces that set; an empty sequence disables
            potentials.
        resampling_group_size: Particles per independent resampling group;
            ``None`` resamples the whole batch as one group.
        resampling_interval: Steps between systematic resamples.
        ess_threshold: Effective-sample-size fraction that triggers a resample.
    """

    num_steps: int = 200
    potentials: Sequence[Potential] = field(default_factory=get_default_potentials)
    resampling_interval: int | None = None
    resampling_group_size: int | None = None
    ess_threshold: float | None = 0.9
    weight_update: WeightUpdate = "guidance"
    beta_power: float = 4.0
    reheat: Reheat = "sigma"
    gamma_0: float = 0.8
    gamma_min: float = 0.0

    def __call__(
        self,
        *,
        batch: BatchAllAtomStructure,
        score_model: InferenceModel[TrunkEmbeddings | CPTrunkEmbeddings],
        trunk_embeddings: TrunkEmbeddings | CPTrunkEmbeddings,
        batch_size: int,
        tracker: Tracker | None = None,
    ) -> BatchAllAtomStructure:
        if isinstance(trunk_embeddings, CPTrunkEmbeddings):
            raise NotImplementedError("CP FKC integration is not implemented yet.")
        return edm_fkc_sampler(
            batch=batch,
            score_model=score_model,
            trunk_embeddings=trunk_embeddings,
            multiplicity=batch_size,
            tracker=tracker,
            **vars(self),
        )


__all__ = ["EDMSampler", "FKCSampler", "GuidedFKSampler", "PlanSampler", "Sampler"]
