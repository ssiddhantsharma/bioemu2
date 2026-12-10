"""Plan-based EDM sampling: fewer denoiser calls, on published schedules.

BioEmu2's cost is one denoiser call per step, 200 steps per sample. This module
replaces the fixed 200-step loop with a *plan*: a per-step list of
``(sigma, sigma_next, gamma, order, cache)`` decisions, where a step may reuse
the previous denoiser output instead of calling the model, and the churn-free
tail may take a second-order Heun correction.

Where the plans come from
-------------------------
The schedules here are not invented. They are the published results of a
sampler study run on the **official PyTorch BioEmu2 on an A100**, against the
200-step reference ensemble, by bios-labs (MIT, HF ``bios-labs/BioEmu2-MLX``,
``research/32_sampler_study.md`` and ``research/r2/sampler/REPORT.md``;
134 runs, ~7 A100-h). The MLX port in that repo is Apple-only and none of it is
used here -- only the schedules and the step algebra, which are backend-agnostic
and were measured in torch in the first place.

Reported against the 200-step reference, 1000 samples per set, judged on a
19-metric two-sample harness whose pass bar is a split-half noise floor of the
reference ensemble itself:

===============  ====  ==========  ====================================================
preset           NFE   speedup     fidelity (A100, official PyTorch)
===============  ====  ==========  ====================================================
official         200   1.00x       the upstream algorithm, reproduced step for step
fast             100   2.0x        19/19 on chignolin/villin/ubq, 2 seeds each
fast-reuse       45-63 3.0-3.7x    19/19 in 8 of 9 small-protein sets; AdK 19/19 x2
turbo             49   4.0x        near-preserving: ensembles 3-6 % narrower
structure-fast    25   8.0x        structure mode only; lDDT/TM >= the reference
===============  ====  ==========  ====================================================

``fast-reuse`` is size-adaptive: 45 NFE at 10 residues, 49 at 76, 63 at 214,
because the reuse is triggered by measured drift rather than by a fixed mask.
Its propagation kinetics were checked too -- per-lag displacement +0.3 %
(95 % CI -1.9...+2.5), 19/19 at lag 1 and at lag 5 -- which is the property
this repo's ``propagate`` stage depends on.

What *cannot* be sped up this way
---------------------------------
The reference ensemble is the gamma0=0.8 churned-Euler discretisation, not the
continuous SDE it approximates. Integrating the churned part more accurately
makes ensembles *wider*: stochastic Heun +24...+71 % RMSF, Restart +15...+33 %,
coarser churn above 16 A +4 %. DPM-Solver++(2M/3M), RK3 and rho=4 reallocation
were all measured and rejected. A faster sampler has to reproduce the chain,
not solve it better. Hence: Heun only on the gamma=0 tail, and reuse (a
zero-order hold) rather than extrapolation -- linear extrapolation of D was
measured and is worse than holding it.

Layout
------
The planning half (everything above ``plan_sampler``) is pure standard library,
so ``build_plan`` and ``plan_nfe`` price a schedule without importing torch or
loading a checkpoint. ``PlanSampler`` in ``bioemu2.denoising.samplers`` is the
``Sampler`` that runs one.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch

from bioemu2.biomoa.models.score_model import TrunkEmbeddings
from bioemu2.context_parallel.models.score_model import (
    CPTrunkEmbeddings as DistributedTrunkEmbeddings,
)
from bioemu2.denoising import cp_sync
from bioemu2.denoising.augmentation import augment_coordinates
from bioemu2.denoising.edm import edm_sample_schedule
from bioemu2.denoising.rigid_align import matmul_transpose_no_tf32, weighted_rigid_align
from bioemu2.model import InferenceModel
from bioemu2.structure import BatchAllAtomStructure
from bioemu2.structure.inference_inputs import broadcast_multiplicity

# The checkpoint's EDM schedule, in the dimensionless units bioemu2 stores it in.
# Multiplied by SIGMA_DATA these give the angstrom sigmas the band edges below use.
SIGMA_MIN = 0.0004
SIGMA_MAX = 160.0
SIGMA_DATA = 16.0

SIGMA_MIN_A = SIGMA_MIN * SIGMA_DATA  # 0.0064 A
SIGMA_MAX_A = SIGMA_MAX * SIGMA_DATA  # 2560 A

Order = Literal["euler", "heun"]
Cache = bool | Literal["dyn"]


def _f32(x: float) -> float:
    """Round to float32 and back, the way reading a float32 tensor does.

    Upstream holds the churn factor in a float32 tensor and calls ``.item()``
    on it, so its gamma is 0.800000011920929 rather than 0.8. Carrying the
    exact literal instead would leave `official` a hair off the sampler it is
    supposed to BE, and a 1e-4 drift that nobody can explain is worse than a
    1e-4 drift that nobody has.
    """
    return struct.unpack("f", struct.pack("f", x))[0]


@dataclass(frozen=True)
class Step:
    """One denoising step.

    Attributes:
        sigma: Noise level entering the step, in angstrom.
        sigma_next: Noise level leaving the step, in angstrom. Zero on the last.
        gamma: Churn factor, applied as ``t_hat = sigma * (1 + gamma)``.
        order: ``euler`` (one denoiser call) or ``heun`` (two).
        cache: ``False`` to call the denoiser, ``True`` to reuse the previous
            output unconditionally, ``"dyn"`` to let the drift trigger decide.
    """

    sigma: float
    sigma_next: float
    gamma: float
    order: Order
    cache: Cache

    @property
    def t_hat(self) -> float:
        return self.sigma * (1.0 + self.gamma)

    def noise_std(self, noise_scale: float) -> float:
        return noise_scale * math.sqrt(max(self.t_hat**2 - self.sigma**2, 0.0))


# -----------------------------------------------------------------------------
#  presets
# -----------------------------------------------------------------------------

#: Plan specifications. ``official`` reproduces ``bioemu2.denoising.edm.edm_sampler``
#: step for step; see ``tests/test_plan_sampler.py``.
PRESETS: dict[str, dict[str, Any]] = {
    "official": {
        "grid": {"type": "rho", "N": 200},
    },
    # Heun on the gamma=0 tail only. An 83-point grid costs 100 denoiser calls
    # because each tail step takes two. 19/19 on three systems x two seeds,
    # RMSF bias -1...-3 % (inside the seed-vs-seed band).
    "fast": {
        "grid": {"type": "rho", "N": 83},
        "tail_order": "heun",
    },
    # Same shape at 41 points = 49 calls. Near-preserving: a consistent 3-6 %
    # narrowing and 6 % shorter propagation steps. Screening and exploration,
    # not quantitative populations or kinetics.
    "turbo": {
        "grid": {"type": "rho", "N": 41},
        "tail_order": "heun",
    },
    # Drift-triggered reuse. The official grid's density above 16 A (122 churned
    # steps) is kept, but the denoiser output D is held and re-evaluated only
    # every 16 steps, until the Kabsch-RMS change between consecutive
    # evaluations exceeds 1.5x its own high-sigma floor -- the point where the
    # global fold starts to form -- after which it is re-evaluated every 2nd
    # step. Then 22 churned Euler steps across 1-16 A and a 6-point Heun tail.
    # 45 NFE at 10 residues, 49 at 76, 63 at 214.
    "fast-reuse": {
        "grid": {
            "type": "bands",
            "edges": [SIGMA_MAX_A, 16.0, 1.0, SIGMA_MIN_A],
            "counts": [122, 22, 6],
        },
        "tail_order": "heun",
        "cache_trigger": {
            "above_A": 16.0,
            "every": 16,
            "every_after": 2,
            "ratio": 1.5,
            "n_floor": 3,
        },
    },
    # Structure mode only (step_scale 1.5): the deterministic gamma0=0 ODE.
    # Mean RMSD/TM to native equals or beats the 200-step reference. Collapses
    # below ~25 steps, so this is the floor, not a starting point.
    "structure-fast": {
        "grid": {"type": "rho", "N": 25},
        "gamma_0": 0.0,
    },
}


# -----------------------------------------------------------------------------
#  plan construction
# -----------------------------------------------------------------------------


def rho_grid(n: int, smin_a: float, smax_a: float, rho: float = 7.0) -> list[float]:
    """Karras rho-spaced sigma grid, in angstrom, descending. ``n`` points."""
    if n < 2:
        raise ValueError(f"grid needs at least 2 points, got {n}.")
    inv = 1.0 / rho
    return [(smax_a**inv + i / (n - 1) * (smin_a**inv - smax_a**inv)) ** rho for i in range(n)]


def _band_grid(edges: list[float], counts: list[int], rho: float) -> list[float]:
    """Concatenate rho-spaced segments between consecutive ``edges``.

    Each band contributes ``counts[k]`` points spanning ``[edges[k], edges[k+1])``
    half-open, so the bands do not double up at their shared boundary; the final
    edge is appended once at the end.
    """
    if len(counts) != len(edges) - 1:
        raise ValueError(f"bands grid needs len(counts) == len(edges) - 1, got {counts} / {edges}.")
    inv = 1.0 / rho
    sigmas: list[float] = []
    for k, n in enumerate(counts):
        if n < 1:
            raise ValueError(f"band {k} needs at least 1 point, got {n}.")
        a, b = edges[k] ** inv, edges[k + 1] ** inv
        sigmas += [(a + i / n * (b - a)) ** rho for i in range(n)]
    sigmas.append(edges[-1])
    return sigmas


def build_plan(
    spec: dict[str, Any],
    *,
    sigma_min_a: float = SIGMA_MIN_A,
    sigma_max_a: float = SIGMA_MAX_A,
    sigmas: list[float] | None = None,
) -> list[Step]:
    """Expand a plan specification into a per-step schedule.

    Spec keys, all optional except ``grid``:

    ``grid``
        ``{"type": "rho", "N": int}``, ``{"type": "bands", "edges": [...],
        "counts": [...]}`` or ``{"type": "explicit", "sigmas": [...]}``. Plus
        ``rho`` (default 7), ``smin_A``/``smax_A`` (rho grids), and
        ``truncate_above_A``/``truncate_below_A``, which drop grid points
        outside a range *without* redistributing the rest -- so truncating the
        tail below 0.05 A removes steps and changes nothing else.
    ``gamma_0`` (0.8), ``gamma_min`` (1.0 A), ``s_tmax``
        Churn, as in Karras Algorithm 2. Note the gamma for a step is read off
        its *outgoing* sigma, which is what upstream does.
    ``churn_order`` / ``tail_order``
        ``euler`` (default) or ``heun``, for the churned and churn-free parts.
        The step into sigma=0 is always Euler.
    ``cache``
        A rule, or list of rules, ``{"above_A", "below_A", "every", "offset"}``
        or ``{"above_A", "below_A", "pattern": [bool, ...]}``: a fixed reuse
        mask over churned steps in that sigma band.
    ``cache_trigger``
        ``{"above_A", "every", "every_after", "ratio", "n_floor"}``: marks
        churned steps above ``above_A`` as ``"dyn"``, to be resolved at run
        time by :class:`DriftTrigger`.
    ``noise_scale`` (1.0)

    The first step never reuses: there is nothing to reuse yet.

    ``sigmas`` overrides the grid construction with a precomputed list, in
    angstrom and descending, without the trailing zero. Everything else -- the
    churn mask, the orders, the reuse rules -- is applied on top unchanged.
    """
    grid = spec.get("grid", {"type": "rho", "N": 200})
    rho = float(grid.get("rho", 7.0))

    kind = grid.get("type")
    if sigmas is not None:
        # Supplied by PlanSampler, which builds the grid in torch on the
        # sampling device. See PlanSampler._sigma_grid for why that matters.
        sigmas = list(sigmas)
    elif kind == "rho":
        sigmas = rho_grid(
            int(grid["N"]),
            float(grid.get("smin_A", sigma_min_a)),
            float(grid.get("smax_A", sigma_max_a)),
            rho,
        )
    elif kind == "bands":
        sigmas = _band_grid([float(e) for e in grid["edges"]], list(grid["counts"]), rho)
    elif kind == "explicit":
        sigmas = [float(s) for s in grid["sigmas"]]
    else:
        raise ValueError(f"unknown grid type {kind!r}.")

    assert sigmas is not None
    if grid.get("truncate_above_A") is not None:
        sigmas = [s for s in sigmas if s <= float(grid["truncate_above_A"])]
    if grid.get("truncate_below_A") is not None:
        sigmas = [s for s in sigmas if s >= float(grid["truncate_below_A"])]
    if len(sigmas) < 2:
        raise ValueError("plan needs at least 2 sigma points after truncation.")
    sigmas = [*sigmas, 0.0]

    gamma_0 = _f32(float(spec.get("gamma_0", 0.8)))
    gamma_min = float(spec.get("gamma_min", 1.0))
    s_tmax = float(spec.get("s_tmax", math.inf))
    gammas = [gamma_0 if gamma_min < s <= s_tmax else 0.0 for s in sigmas]

    churn_order: Order = spec.get("churn_order", "euler")
    tail_order: Order = spec.get("tail_order", "euler")
    for order in (churn_order, tail_order):
        if order not in ("euler", "heun"):
            raise ValueError(f"unknown step order {order!r}.")

    cache = spec.get("cache")
    rules: list[dict[str, Any]] = cache if isinstance(cache, list) else ([cache] if cache else [])
    trigger = spec.get("cache_trigger")
    seen = [0] * len(rules)

    plan: list[Step] = []
    for i in range(len(sigmas) - 1):
        sigma, sigma_next, gamma = sigmas[i], sigmas[i + 1], gammas[i + 1]
        # The churned part and the tail can take different orders. The last step
        # lands exactly on sigma=0, where a Heun corrector has nothing to
        # correct against, so it stays Euler.
        order = churn_order if (gamma > 0 or sigma_next > gamma_min) else tail_order
        if sigma_next == 0:
            order = "euler"

        reuse: Cache = False
        for j, rule in enumerate(rules):
            if gamma > 0 and rule.get("above_A", 0.0) < sigma_next <= rule.get("below_A", math.inf):
                pattern = rule.get("pattern")
                if pattern:
                    reuse = not pattern[seen[j] % len(pattern)]
                else:
                    reuse = seen[j] % int(rule["every"]) != int(rule.get("offset", 0))
                seen[j] += 1
                break
        if trigger and gamma > 0 and sigma_next > float(trigger.get("above_A", 16.0)):
            reuse = "dyn"
        if i == 0:
            reuse = False

        plan.append(Step(sigma, sigma_next, gamma, order, reuse))
    return plan


def plan_nfe(plan: list[Step]) -> int:
    """Denoiser calls per sample.

    Exact for a plan with no ``"dyn"`` steps. With a drift trigger this is a
    *lower* bound: ``"dyn"`` steps are counted as cached, and the trigger only
    ever adds evaluations. ``PlanSampler`` records the realised count in
    :attr:`PlanSampler.last_nfe`.
    """
    return sum(0 if s.cache else (2 if s.order == "heun" and s.sigma_next > 0 else 1) for s in plan)


class DriftTrigger:
    """Decides when a ``"dyn"`` step must call the denoiser.

    The denoiser output ``D`` is held across steps and re-evaluated every
    ``every`` steps. While holding, the Kabsch-RMS change between consecutive
    evaluations is accumulated; the median of the first ``n_floor`` changes is
    taken as that system's high-sigma floor, and the first change exceeding
    ``ratio`` times the floor marks the point where the global fold begins to
    form. From there the interval tightens to ``every_after``.

    This is what makes the schedule size-adaptive: a 214-residue system trips
    the trigger earlier than a 10-residue one and so spends more calls.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.every = int(cfg.get("every", 16))
        self.every_after = int(cfg.get("every_after", 2))
        self.ratio = float(cfg.get("ratio", 1.5))
        self.n_floor = int(cfg.get("n_floor", 3))
        self.since = 0
        self.deltas: list[float] = []
        self.floor: float | None = None
        self.triggered = False
        self.trigger_sigma: float | None = None

    def should_evaluate(self) -> bool:
        """Advance one held step and report whether this one must be evaluated."""
        self.since += 1
        return self.since >= (self.every_after if self.triggered else self.every)

    def record(self, drift: float | None, sigma: float) -> None:
        """Feed back the drift measured at an evaluated step.

        ``drift`` is ``None`` once the trigger has fired: the interval is fixed
        from then on, so there is nothing left to decide and the extra Kabsch
        is not worth paying for.
        """
        self.since = 0
        if self.triggered or drift is None:
            return
        self.deltas.append(drift)
        if self.floor is None:
            if len(self.deltas) >= self.n_floor:
                self.floor = sorted(self.deltas)[len(self.deltas) // 2]
        elif drift > self.ratio * max(self.floor, 1e-3):
            self.triggered = True
            self.trigger_sigma = sigma


def resolve_spec(preset: str | None, spec: dict[str, Any] | None) -> dict[str, Any]:
    """Pick the plan specification from a preset name or an inline spec."""
    if (preset is None) == (spec is None):
        raise ValueError("give exactly one of preset or spec.")
    if spec is not None:
        return spec
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}.")
    return PRESETS[preset]


# -----------------------------------------------------------------------------
#  the sampler
# -----------------------------------------------------------------------------


def check_schedule(schedule: Any) -> None:
    """Refuse a checkpoint whose sigma range the plan's angstrom edges do not match.

    ``fast-reuse`` names its band edges in absolute angstrom (2560 / 16 / 1 /
    0.0064). Those are the preview checkpoint's range. On a checkpoint with
    a different range the same numbers would silently mean something else --
    a different fraction of the trajectory churned, a different tail -- so
    this raises rather than running a schedule nobody measured.
    """
    got = (
        float(schedule.sigma_min) * float(schedule.sigma_data),
        float(schedule.sigma_max) * float(schedule.sigma_data),
    )
    want = (SIGMA_MIN_A, SIGMA_MAX_A)
    if not all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(got, want, strict=True)):
        raise ValueError(
            f"PlanSampler's schedules were measured on a checkpoint with sigma range "
            f"{want[0]:g}-{want[1]:g} A; this one is {got[0]:g}-{got[1]:g} A. Re-derive the "
            "band edges for this checkpoint before using a plan preset."
        )


def sigma_grid(spec: dict[str, Any], schedule: Any, device: torch.device) -> list[float]:
    """Build the sigma grid in torch, on the sampling device.

    Not a detail. Upstream builds its grid as float32 tensors on the device
    and then calls ``.item()``; the pure-Python planner above works in
    float64. The two agree to about seven digits, which over 200 steps
    shows up in the fourth decimal of the output coordinates -- enough that
    ``preset="official"`` would not be the upstream sampler, only something
    very close to it. Building the numbers the way upstream builds them
    keeps the plan machinery free of any numerical opinion of its own, so
    an A/B between presets measures the schedule and nothing else.

    Returns the grid in angstrom, descending, without the trailing zero
    (:func:`build_plan` appends that).
    """
    grid = spec.get("grid", {"type": "rho", "N": 200})
    rho = int(grid.get("rho", 7))
    data = float(schedule.sigma_data)

    if grid["type"] == "rho":
        sigmas = edm_sample_schedule(
            int(grid["N"]),
            device=device,
            sigma_min=float(grid.get("smin_A", SIGMA_MIN_A)) / data,
            sigma_max=float(grid.get("smax_A", SIGMA_MAX_A)) / data,
            sigma_data=data,
            rho=rho,
        )
        return [float(v) for v in sigmas[:-1]]

    if grid["type"] == "explicit":
        return [float(s) for s in grid["sigmas"]]

    # Bands, in the same float32 arithmetic.
    inv = 1.0 / rho
    edges = [float(e) for e in grid["edges"]]
    counts = list(grid["counts"])
    if len(counts) != len(edges) - 1:
        raise ValueError(f"bands grid needs len(counts) == len(edges) - 1, got {counts}.")
    out: list[float] = []
    for k, n in enumerate(counts):
        a = torch.tensor(edges[k], device=device, dtype=torch.float32) ** inv
        b = torch.tensor(edges[k + 1], device=device, dtype=torch.float32) ** inv
        i = torch.arange(n, device=device, dtype=torch.float32)
        out += [float(v) for v in (a + i / n * (b - a)) ** rho]
    out.append(edges[-1])
    return out


def plan_sampler(
    *,
    batch: BatchAllAtomStructure,
    score_model: InferenceModel[TrunkEmbeddings | DistributedTrunkEmbeddings],
    trunk_embeddings: TrunkEmbeddings | DistributedTrunkEmbeddings,
    spec: dict[str, Any],
    step_scale: float = 1.0,
    noise_scale: float = 1.0,
    multiplicity: int = 1,
) -> tuple[BatchAllAtomStructure, dict[str, Any]]:
    """Sample by walking a :func:`build_plan` schedule.

    Same chain as :func:`bioemu2.denoising.edm.edm_sampler` -- same per-step
    SE(3) augmentation, churn, Kabsch alignment and Euler update -- but a step
    may reuse the previous denoiser output instead of calling the model, and
    the churn-free tail may take a Heun correction. With ``PRESETS["official"]``
    it is ``edm_sampler``, to the bit.

    Returns the sampled structures and a diagnostics dict carrying the realised
    denoiser-call count and the sigma at which drift tripped, neither of which
    a static budget can know in advance.
    """
    schedule = score_model.edm_schedule
    check_schedule(schedule)
    device = batch.coords.device
    plan = build_plan(spec, sigmas=sigma_grid(spec, schedule, device))

    if batch.coords.shape[0] != 1:
        raise NotImplementedError("plan_sampler takes one structure per call.")

    context = score_model.compute_static_context(batch, trunk_embeddings, multiplicity)
    is_ito = context.is_dynamics_conditioned is not None and bool(
        context.is_dynamics_conditioned.any()
    )
    atom_mask = batch.atom_mask.repeat_interleave(multiplicity, 0)
    shape = (*atom_mask.shape, 3)

    batch = batch.replace(coords=broadcast_multiplicity(batch.coords, multiplicity))
    x = plan[0].sigma * cp_sync.randn(batch.coords.shape, device=device, dtype=batch.coords.dtype)
    cp_sync.barrier()

    trigger_cfg = spec.get("cache_trigger")
    trigger = DriftTrigger(trigger_cfg) if trigger_cfg else None
    denoised: Any = None  # D, carried in x's frame
    nfe = 0

    def denoise(coords: Any, sigma: float) -> Any:
        sigmas = torch.full((coords.shape[0],), sigma, device=device)
        with torch.no_grad():
            return score_model.denoise(
                context=context,
                trunk_embeddings=trunk_embeddings,
                coords=coords,
                sigmas=sigmas,
            ).denoised_coords

    for step in plan:
        # Resolve a drift-gated step before anything else, so the random
        # stream does not depend on the decision.
        if step.cache == "dyn":
            assert trigger is not None
            evaluate = trigger.should_evaluate()
            kind: str = step.order if evaluate else "cache"
        else:
            evaluate = False
            kind = "cache" if step.cache else step.order
        if kind == "cache" and denoised is None:
            raise AssertionError("a plan's first step must call the denoiser.")

        random_r, random_tr = cp_sync.random_augmentation(
            multiplicity, device=device, dtype=x.dtype
        )
        # D rides along on x's rigid map. Augmenting it on its own centroid
        # would shift it relative to x, and D is only meaningful in x's frame.
        x, carried = _augment_pair(x, denoised, random_r, random_tr, atom_mask)
        if is_ito:
            assert context.coords_cond is not None
            context = replace(
                context,
                coords_cond=augment_coordinates(
                    context.coords_cond, random_r, random_tr, atom_mask
                ),
            )

        t_hat = step.t_hat
        noise_std = step.noise_std(noise_scale)
        dsig = step_scale * (step.sigma_next - t_hat)
        eps = noise_std * cp_sync.randn(shape, device=device)
        x_noisy = x + eps

        previous = carried
        if kind == "cache":
            current = carried
        else:
            current = denoise(x_noisy, t_hat)
            nfe += 1

        x_noisy, _ = _align_map(x_noisy, current, atom_mask)

        if kind == "heun" and step.sigma_next > 0:
            # Predictor is the official Euler step; corrector denoises at
            # sigma_next. Everything is mapped into the corrector's frame
            # before the slopes are averaged, because the two denoiser
            # outputs are only defined up to a rigid motion.
            x_euler = x_noisy + dsig * (x_noisy - current) / t_hat
            second = denoise(x_euler, step.sigma_next)
            nfe += 1
            x_euler, apply = _align_map(x_euler, second, atom_mask)
            x_noisy, first = apply(x_noisy), apply(current)
            x = x_noisy + dsig * 0.5 * (
                (x_noisy - first) / t_hat + (x_euler - second) / step.sigma_next
            )
            current = second
        else:
            # Upstream forms (noisy - denoised) / t_hat first and scales
            # that, so the parenthesisation here is not cosmetic: the other
            # grouping rounds differently and `official` stops being
            # bit-identical to edm_sampler.
            x = x_noisy + dsig * ((x_noisy - current) / t_hat)

        denoised = current
        if evaluate and trigger is not None:
            drift = None if trigger.triggered else _kabsch_rms(previous, current, atom_mask)
            trigger.record(drift, step.sigma)

    info = {"nfe": nfe, "trigger_sigma": trigger.trigger_sigma if trigger else None}
    return batch.replace(coords=x), info


# -----------------------------------------------------------------------------
#  torch helpers (imported lazily by the caller)
# -----------------------------------------------------------------------------


def _augment_pair(x: Any, y: Any, rotation: Any, translation: Any, atom_mask: Any) -> tuple:
    """Apply one random rigid motion to ``x`` and carry ``y`` by the same map.

    Mirrors ``bioemu2.denoising.augmentation.augment_coordinates`` -- centre on
    the masked centroid, rotate, translate -- except that ``y`` is centred on
    *x's* centroid, not its own.
    """
    mask = atom_mask[..., None]
    centroid = (x * mask).sum(dim=-2, keepdim=True) / mask.sum(dim=-2, keepdim=True)
    moved = torch.einsum("...md,...ds->...ms", x - centroid, rotation) + translation
    if y is None:
        return moved, None
    return moved, torch.einsum("...md,...ds->...ms", y - centroid, rotation) + translation


def _align_map(src: Any, dst: Any, atom_mask: Any):
    """Kabsch ``src`` onto ``dst``; return the aligned coords and the same map as a function.

    The rotation comes from upstream's ``weighted_rigid_align`` unchanged, so an
    all-Euler plan is bit-identical to ``edm_sampler``. The centroids are
    recomputed here only to rebuild the map for other tensors, which the Heun
    corrector needs.
    """
    with torch.autocast("cuda", enabled=False):
        src_f, dst_f, mask_f = src.float(), dst.float(), atom_mask.float()
        weights = (mask_f * mask_f).unsqueeze(-1)
        total = weights.sum(dim=1, keepdim=True)
        src_centroid = (src_f * weights).sum(dim=1, keepdim=True) / total
        dst_centroid = (dst_f * weights).sum(dim=1, keepdim=True) / total
        aligned, rotation, _ = weighted_rigid_align(src_f, dst_f, mask_f, mask_f)

    def apply(y: Any) -> Any:
        with torch.autocast("cuda", enabled=False):
            out = matmul_transpose_no_tf32(y.float() - src_centroid, rotation) + dst_centroid
        return out.to(y)

    return aligned.to(src), apply


def _kabsch_rms(a: Any, b: Any, atom_mask: Any) -> float:
    """Batch-mean RMS between two coordinate sets after Kabsch alignment, in angstrom.

    Frame-invariant by construction, which it has to be: ``a`` and ``b`` were
    produced in different randomly augmented frames.
    """
    with torch.autocast("cuda", enabled=False):
        mask = atom_mask.float()
        target = b.float()
        aligned, _, _ = weighted_rigid_align(a.float(), target, mask, mask)
        sq = (((aligned - target) ** 2).sum(-1) * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
        return float(torch.sqrt(sq).mean().item())


__all__ = [
    "PRESETS",
    "DriftTrigger",
    "Step",
    "build_plan",
    "check_schedule",
    "plan_nfe",
    "plan_sampler",
    "resolve_spec",
    "rho_grid",
    "sigma_grid",
]
