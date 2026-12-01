"""The adjoint variants: `sensitivity` against finite differences of the cost, and
`superposition_sensitivity` against `sensitivity`.

The reference cost goes through `simulate`, so no check reuses the adjoint module's own
forward pass. The adjoint steps the exact transpose of the forward operator at every
`space_order`, so the agreement is round-off rather than truncation, tight enough to
catch a wrong prefactor, a one-step misalignment or a missing cell weight. Above order 2
that transpose departs from the forward step only near the walls (the graded rows, the
halved wall cell and the ghost folded onto its mirror), so the high-order checks probe
walls, corners and rows 2 .. 2R on a sharp material, and one adjoint step is pinned to the
transpose of one forward step on its own, across dimensions, orders and face layouts.
Folding the ghosts in, the fused step reads none of lambda's, which lets `sensitivity` step
lambda without a refill: pinned bit for bit against ghosts filled with garbage. Its 2D
forward advancing whole blocks of steps into the history is pinned bit for bit to the
launched one.

For the pressure classes `sensitivity` fuses both gradients into the adjoint step and
sums the inertia term by parts in time, so it is pinned at round-off to the separate
`gradient_kernel` that `reconstruction_sensitivity` keeps, with a sensor on a source,
since the injected adjoint load is the one piece the excitation launch adds back on
its own. `superposition_sensitivity` fuses its integrands one triplet late in the same
way, and is pinned at round-off to the separate `frechet_kernel` path.

`sensitivity` is checked damped as well as lossless: the same step kernel serves both
passes there, since marching the adjoint backwards is what transposes the damped
recursion, and the finite difference is what pins the one place damping does not
cancel: the excitation sharing the update's 1 / (1 + beta) divisor. The refusal belongs
to `superposition_sensitivity` alone, whose time reversal needs a lossless operator.

The superposition variant is pinned against the exact adjoint rather than against
finite differences, so what these tests fix are the two departures it is allowed (the
symmetric Frechet form and the k^2 bias) and the property it exists for, that its
memory does not grow with N.

`source_sensitivity` differentiates the same cost with respect to the source signal
instead, so what it has to get right is a transpose rather than a bilinear form: the
cell weight at the source, the `source_factor` of whichever wave equation is running,
the damped divisor, and the time index the adjoint is read at. Each is checked against
finite differences of the signal, and once more through `point_source` and
`collect_source`, the coordinate path a driver takes.

`reconstruction_sensitivity` is allowed no departure at all: replaying the strip leaves
the reverse march reading only reversible nodes, so it is pinned to `sensitivity` at
round-off rather than at a tolerance, damped as well as lossless. What can break it is
the strip being too thin for the stencil, which shows up as a gradient error growing
with `space_order`, and a damping field that leaves nothing to rebuild from, which has
to raise. A strip stored narrower is the one departure it opts into, pinned at the
tolerance its precision allows.

`spectral_sensitivity` is exact only once both of its runs have decayed, so it is pinned
to `sensitivity` on a uniformly damped domain, at a tolerance its own `decay` diagnostic
sets, and has to warn when the run stops short of that and raise when the cost does not
read the record through its spectrum.

`DampingGradientTest` pins the gradient with respect to the damping field that
`Simulation.gradients` asks for. It is checked against finite differences of the field
through both the fused adjoint, which sums it by parts in time and adds the adjoint
load's share apart (hence a sensor on the source), and the separate gradient kernel; the
spectral variant against `sensitivity`; and the material gradients are pinned bit for
bit to those of a run that does not ask for it, since the request must change nothing
else.

`PmlTest` pins the perfectly matched layer's transpose, which the adjoint steps by hand
next to the interior one: the ghost read folded onto its mirror (odd on a Dirichlet
face), the cell weight and inertia the stepped field carries, and the fused step's
inertia gradient patched for the share added after it. The source gradient checks the
transpose alone and at every node, sensors inside the layer included; the material
gradient checks it outside the layer, where the gradient is exact and not zeroed.
`reconstruction_sensitivity` replays the strip in front of the layer and so has to
match `sensitivity` at round-off, and `spectral_sensitivity` needs no damping at all
once the layer opens the domain.
"""

import itertools
import math
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from cuwave.sensitivity import checkpoint_schedule

from cuwave.backend import ON_GPU, cp
from cuwave.boundary import (
    Dirichlet,
    Neumann,
    Pml,
    define_boundary,
    pad_for_sponge,
    pml_nodes,
    sponge,
)
from cuwave.boundary import Clamped, Conductor, Magnetic, Traction
from cuwave.anisotropic import AnisotropicElasticWave
from cuwave.elastic import ElasticWave
from cuwave.maxwell import DielectricWave
from cuwave.scalar import AcousticWave, ScalarWave
from cuwave.sensitivity import (
    l2_misfit,
    reconstruction_nodes,
    reconstruction_sensitivity,
    sensitivity,
    source_sensitivity,
    spectral_sensitivity,
    superposition_sensitivity,
)
from cuwave.utils import collect_source, intensity, point_source
from cuwave.signals import ricker
from cuwave.wave import (
    apply_cell_weights,
    Source,
    compile_kernels,
    define_excitation,
    flatten_indices,
    grid_coords,
    sensor_cell_weights,
    simulate,
    stable_dt,
)

NC = 30  # logical grid points per axis (ghosts included)
NSTEPS = 120  # long enough for the wave to reach the sensors and reflect

# air / solid, as in examples/sensitivity/acoustic2D_sensitivity.py
RHO1, RHO2 = 1.204, 2643.0
KAPPA1, KAPPA2 = 1.419e5, 6.87e8


def _scalar(order=2, N=NSTEPS, res=NC, precision="float64", boundary=None):
    Nx, dx = (res, res - 2), (1.0 / (res - 3),) * 2
    return ScalarWave(
        Nx,
        dx,
        N,
        0.85 * stable_dt(dx, 1.0, order),
        (4, 32),
        precision=precision,
        space_order=order,
        wavespeed=1.0,
        density=1.3,
        boundary=boundary,
    )


def _acoustic(order=2, N=NSTEPS, res=NC, precision="float64"):
    Nx, dx = (res, res - 2), (1.0 / (res - 3),) * 2
    speed = math.sqrt(KAPPA2 / RHO2)
    return AcousticWave(
        Nx,
        dx,
        N,
        0.85 * stable_dt(dx, speed, order),
        (4, 32),
        precision=precision,
        space_order=order,
        rho1=RHO1,
        rho2=RHO2,
        kappa1=KAPPA1,
        kappa2=KAPPA2,
    )


def _source(sim, frequency, position):
    t = np.linspace(0, (sim.N - 1) * sim.dt, sim.N)
    signal = ricker(t, 1.0, frequency) / np.prod(sim.dx)
    return Source(
        cp.array([[position[0]], [position[1]]], dtype=cp.int32),
        cp.asarray(signal[:, None], dtype=sim.dtype),
    )


def _finite_difference(cost, field, nodes, h=1e-7):
    # central difference of the cost w.r.t. single nodes of the indicator field
    out = []
    for node in nodes:
        base = float(field[node])
        field[node] = base + h
        plus = cost()
        field[node] = base - h
        minus = cost()
        field[node] = base
        out.append((plus - minus) / (2.0 * h))
    return np.array(out)


def _damp(sim, indicator, beta):
    """Copy of `sim` damped to a uniform `beta`, whatever inertia its parametrization gives."""
    minv = sim.inverse_inertia(indicator)
    field = cp.ascontiguousarray((2.0 * beta / sim.dt / minv).astype(sim.dtype))
    return replace(sim, damping=field)


def _sponged(order=2, N=NSTEPS, res=NC, beta=0.05, precision="float64"):
    """A scalar sim grown by a five-node sponge, the layout `pad_for_sponge` builds."""
    dx = (1.0 / (res - 3),) * 2
    Nx, width, _, _ = pad_for_sponge((res, res - 2), dx, 5.0 * dx[0])
    sim = ScalarWave(
        Nx,
        dx,
        N,
        0.85 * stable_dt(dx, 1.0, order),
        (4, 32),
        precision=precision,
        space_order=order,
        wavespeed=1.0,
        density=1.3,
    )
    field = sponge(sim, cp.ones(sim.Nx_padded, dtype=sim.dtype), width, beta)
    return replace(sim, damping=field)


def _matched(order=2, kind="scalar", boundary=None, faces=None, N=160, ndim=2):
    """A sim with a six-node pml behind `faces`, its region of interest 26 nodes wide."""
    res, width = 26, 6
    Nx = (res + 2 * width, res + 2 * width - 3, res + 2 * width - 1)[:ndim]
    dx = (1.0 / (res - 3),) * ndim
    threads = {1: (64,), 2: (4, 32), 3: (2, 4, 32)}[ndim]
    speed = math.sqrt(5.0) if kind == "acoustic" else 1.0
    # the vector equations need the CFS shift, the elastic ones a clamped back wall
    shift = 2.0 if kind in ("elastic", "anisotropic", "maxwell") else 0.0
    common = dict(
        precision="float64",
        space_order=order,
        boundary=boundary,
        pml=Pml(width, speed, frequency=shift, faces=faces),
    )
    dt = (0.85 if kind in ("scalar", "acoustic") else 0.6) * stable_dt(dx, speed, order)
    lame = dict(density=1.0, wavespeed_p=1.0, wavespeed_s=0.6)
    if kind == "scalar":
        return ScalarWave(Nx, dx, N, dt, threads, wavespeed=1.0, density=1.3, **common)
    if kind == "elastic":
        return ElasticWave(Nx, dx, N, dt, threads, **lame, **common)
    if kind == "anisotropic":
        return AnisotropicElasticWave(Nx, dx, N, dt, threads, **lame, **common)
    if kind == "maxwell":
        eps = dict(permittivity1=1.0, permittivity2=4.0)
        return DielectricWave(Nx, dx, N, dt, threads, **eps, **common)
    return AcousticWave(
        Nx, dx, N, dt, threads, rho1=1.0, rho2=3.0, kappa1=1.0, kappa2=5.0, **common
    )


def _problem(sim, frequency, base):
    # wall, corner and interior, so a misweighting cannot hide in a global factor
    source = _source(sim, frequency, (1, sim.Nx[1] // 2))
    sensors = cp.array(
        [[1, sim.Nx[0] - 2, sim.Nx[0] // 3], [5, sim.Nx[1] - 2, sim.Nx[1] // 3]],
        dtype=cp.int32,
    )
    x, y = grid_coords(sim.Nx, sim.dx, dtype=sim.dtype)
    # smooth, so the material has a continuum limit and refinement means something
    indicator = cp.ascontiguousarray(
        base + 0.25 * cp.sin(2 * math.pi * x) * cp.cos(3 * math.pi * y),
        dtype=sim.dtype,
    )
    objective = l2_misfit(cp.zeros((sim.N, sensors.shape[1]), dtype=sim.dtype))
    return source, sensors, indicator, objective


def _combine(sim, grads, indicator=None):
    d_mass, d_stiff = sim.parametrization_jacobian(indicator)
    return d_mass * grads["mass"] + d_stiff * grads["stiff"]


def _discrepancy(sim, a, b):
    # interior only: the Frechet form has no wall closure, so the ring differs most
    sl = tuple(slice(2, n - 2) for n in sim.Nx)
    a, b = a[sl], b[sl]
    rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
    cos = float(cp.sum(a * b) / (cp.linalg.norm(a) * cp.linalg.norm(b)))
    return rel, cos


class GradientTest(unittest.TestCase):
    def _nodes(self, sim):
        # a wall node per axis, a corner, interior: the ring pins the cell weights
        hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
        return [(1, 12), (hi0, 12), (1, 1), (11, 9), (17, 14), (2, 7), (8, hi1)]

    def _sensors(self, sim):
        # wall, corner and interior, so a misweighting cannot hide in a global factor
        hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
        return cp.array([[1, hi0, hi0, 11], [5, hi1, 9, hi1]], dtype=cp.int32)

    def _check(self, sim, indicator, objective, source, sensors, tol=2e-6, nodes=None):
        cost, grads, traces, _ = sensitivity(sim, source, indicator, sensors, objective)

        def cost_of():
            return objective(simulate(sim, source, indicator, sensors=sensors)[1])[0]

        # a gradient check against a cost of ~0 agrees with anything
        self.assertGreater(
            abs(cost_of()), 1e-9, "the sensors record essentially nothing"
        )
        self.assertAlmostEqual(cost / cost_of(), 1.0, places=10, msg="forward mismatch")

        gradient = _combine(sim, grads, indicator)

        nodes = nodes or self._nodes(sim)
        reference = _finite_difference(cost_of, indicator, nodes)
        adjoint = np.array([float(gradient[n]) for n in nodes])
        scale = max(np.max(np.abs(reference)), 1e-30)
        error = np.max(np.abs(adjoint - reference)) / scale
        self.assertLess(error, tol, f"gradient off by {error:.2e}")
        return traces

    def _random(self, sim, base, spread):
        uniform = cp.asarray(np.random.RandomState(0).rand(*sim.Nx_padded))
        return (base + spread * uniform).astype(sim.dtype)

    def test_scalar_gradient_matches_finite_differences(self):
        sim = _scalar()
        indicator = self._random(sim, 1.0, 0.3)
        source = _source(sim, 4.0, (1, (NC - 2) // 2))
        sensors = self._sensors(sim)
        observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
        self._check(sim, indicator, l2_misfit(observed), source, sensors)

    def test_acoustic_gradient_matches_finite_differences(self):
        # a different linear combination of the two gradients than the scalar case
        sim = _acoustic()
        indicator = self._random(sim, 0.3, 0.3)
        source = _source(sim, 400.0, (1, (NC - 2) // 2))
        sensors = self._sensors(sim)
        observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
        self._check(sim, indicator, l2_misfit(observed), source, sensors)

    def test_damped_gradient_matches_finite_differences(self):
        # a damping proportional to the inertia, so both formulations get the same beta
        beta = 0.02
        for name, lossless_sim, base, hz in (
            ("scalar", _scalar(), 1.0, 4.0),
            ("acoustic", _acoustic(), 0.3, 400.0),
        ):
            with self.subTest(formulation=name):
                indicator = self._random(lossless_sim, base, 0.3)
                source = _source(lossless_sim, hz, (1, (NC - 2) // 2))
                sensors = self._sensors(lossless_sim)
                sim = _damp(lossless_sim, indicator, beta)
                quiet = simulate(sim, source, indicator, sensors=sensors)[1]
                loud = simulate(lossless_sim, source, indicator, sensors=sensors)[1]
                decay = float(cp.linalg.norm(quiet) / cp.linalg.norm(loud))
                print(
                    f"  {name}: beta {beta}, traces at {decay:.3f} of the lossless run"
                )
                self.assertLess(
                    decay, 0.5, "the damping barely changed the forward run"
                )
                self._check(sim, indicator, l2_misfit(quiet * 0.7), source, sensors)

    def test_dirichlet_wall_gradient_matches_finite_differences(self):
        # the cell weights need no Dirichlet variant; (1, 12) still probes the layer
        sim = _scalar(boundary=((Dirichlet, Neumann), (Neumann, Neumann)))
        self.assertEqual(sim.boundary[0][0], Dirichlet)
        indicator = self._random(sim, 1.0, 0.3)
        # off the Dirichlet layer, where a source would drive nothing
        source = _source(sim, 4.0, (5, (NC - 2) // 2))
        hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
        sensors = cp.array([[3, hi0, hi0, 11], [5, hi1, 9, hi1]], dtype=cp.int32)
        observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
        self._check(
            sim,
            indicator,
            l2_misfit(observed),
            source,
            sensors,
            nodes=[(1, 12), (2, 7), (hi0, 12), (11, 9), (8, hi1)],
        )

    def test_arbitrary_objective(self):
        # any differentiable cost works: only its derivative reaches the adjoint
        sim = _scalar()
        indicator = self._random(sim, 1.0, 0.3)
        source = _source(sim, 4.0, (7, (NC - 2) // 2))
        sensors = self._sensors(sim)
        weight = cp.asarray(
            np.random.RandomState(0).rand(sim.N, sensors.shape[1]), dtype=sim.dtype
        )

        def objective(traces):
            return float(cp.sum(weight * traces**3)), 3.0 * weight * traces**2

        self._check(sim, indicator, objective, source, sensors)

    def test_duplicate_excitation_nodes_all_land(self):
        # excitation_kernel uses atomicAdd, so two entries on one node both land
        sim = _scalar(N=1)
        node = (3, 4)
        num = 8  # the same node, several times over, inside one launch
        position = cp.array([[node[0]] * num, [node[1]] * num], dtype=cp.int32)
        signal = cp.asarray(
            np.arange(1, num + 1, dtype=float)[None, :], dtype=sim.dtype
        )
        indicator = cp.ones(sim.Nx_padded, dtype=sim.dtype)
        mat = sim.build_materials(indicator)
        kernels = compile_kernels(sim)
        excitation = define_excitation(sim, position, kernels, mat)

        u = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
        excitation(u, signal, 0)
        # one shared weight over every column, so the total is weight * sum(1..num)
        weight = float(sim.excitation_weights(mat, flatten_indices(sim, position))[0])
        expected = weight * num * (num + 1) / 2
        self.assertAlmostEqual(float(u[node]) / expected, 1.0, places=10)
        self.assertEqual(float(cp.count_nonzero(u)), 1.0, "spilled onto other nodes")

    def test_ghost_material_is_slaved_to_its_mirror(self):
        # build_materials mirrors the ghost ring in place, so the gradient there is 0
        sim = _scalar()
        indicator = self._random(sim, 1.0, 0.3)
        source = _source(sim, 4.0, (1, (NC - 2) // 2))
        sensors = self._sensors(sim)
        objective = l2_misfit(cp.zeros((sim.N, sensors.shape[1]), dtype=sim.dtype))

        _, grads, _, _ = sensitivity(sim, source, indicator, sensors, objective)
        gradient = _combine(sim, grads, indicator)
        for ghost in ((0, 12), (sim.Nx[0] - 1, 12), (12, 0), (12, sim.Nx[1] - 1)):
            self.assertEqual(float(gradient[ghost]), 0.0)

        def cost_of():
            return objective(simulate(sim, source, indicator, sensors=sensors)[1])[0]

        reference = _finite_difference(cost_of, indicator, [(0, 12), (12, 0)], h=1e-3)
        np.testing.assert_allclose(reference, 0.0, atol=1e-12)

        # and the in-place normalisation leaves the ghost equal to its mirror
        self.assertEqual(float(indicator[0, 12]), float(indicator[2, 12]))
        self.assertEqual(float(indicator[12, 0]), float(indicator[12, 2]))

    def test_the_two_cell_weight_paths_agree(self):
        # W is never materialised, so its two paths must agree node for node
        for sim in (_scalar(), _acoustic()):
            with self.subTest(ndim=sim.ndim):
                field = apply_cell_weights(sim, cp.ones(sim.Nx_padded, dtype=sim.dtype))
                hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
                nodes = [(1, 1), (1, 12), (hi0, hi1), (hi0, 12), (12, 1), (11, 9)]
                probe = cp.array(
                    [[i for i, _ in nodes], [j for _, j in nodes]], dtype=cp.int32
                )
                expected = np.array([float(field[n]) for n in nodes])
                np.testing.assert_allclose(
                    cp.asnumpy(sensor_cell_weights(sim, probe)), expected, rtol=0, atol=0
                )
                # and the values are the {1, 1/2, 1/4} the derivation calls for
                self.assertEqual(expected[0], 0.25)
                self.assertEqual(expected[1], 0.5)
                self.assertEqual(expected[-1], 1.0)

    def _sharp(self, sim, base, hz, damp=None):
        # a sharp random material, sources off the wall and sensors on it
        indicator = self._random(sim, base, 0.5 * base)
        source = _source(sim, hz, (5, sim.Nx[1] // 2))
        hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
        sensors = cp.array([[1, hi0, hi0, 11, 3], [5, hi1, 9, hi1, 1]], dtype=cp.int32)
        if damp:
            sim = _damp(sim, indicator, damp)
        observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
        return sim, indicator, l2_misfit(observed), source, sensors

    def _graded_nodes(self, sim):
        # walls, corners and the graded rows 2 .. 2R, where the transpose departs
        hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
        return [(1, 12), (hi0, 12), (1, 1), (2, 7), (3, 9), (4, 4), (5, 2), (7, 12)] + [
            (hi0 - 2, hi1 - 3),
            (11, 9),
            (17, 14),
            (8, hi1),
            (2, 2),
        ]

    def test_high_order_gradient_matches_finite_differences(self):
        mixed = ((Dirichlet, Neumann), (Neumann, Dirichlet))
        for name, sim, base, hz, damp in (
            ("scalar order 4", _scalar(order=4), 1.0, 4.0, None),
            ("scalar order 8", _scalar(order=8), 1.0, 4.0, None),
            (
                "optimized order 8",
                replace(_scalar(order=8), stencil="optimized"),
                1.0,
                4.0,
                None,
            ),
            ("mixed walls order 4", _scalar(order=4, boundary=mixed), 1.0, 4.0, None),
            ("acoustic order 8", _acoustic(order=8), 0.3, 400.0, None),
            ("damped acoustic order 4", _acoustic(order=4), 0.3, 400.0, 0.02),
        ):
            with self.subTest(case=name):
                problem = self._sharp(sim, base, hz, damp)
                self._check(*problem, nodes=self._graded_nodes(sim))

    def test_high_order_gradient_matches_finite_differences_in_3D(self):
        Nx, dx = (20, 18, 16), (1.0 / 17,) * 3
        sim = ScalarWave(
            Nx,
            dx,
            90,
            0.85 * stable_dt(dx, 1.0, 4),
            (2, 4, 32),
            precision="float64",
            space_order=4,
            wavespeed=1.0,
            density=1.3,
            boundary=((Dirichlet, Neumann), (Neumann, Neumann), (Neumann, Dirichlet)),
        )
        indicator = self._random(sim, 1.0, 0.5)
        t = np.linspace(0, (sim.N - 1) * sim.dt, sim.N)
        signal = ricker(t, 1.0, 4.0) / np.prod(sim.dx)
        source = Source(
            cp.array([[6], [9], [8]], dtype=cp.int32),
            cp.asarray(signal[:, None], dtype=sim.dtype),
        )
        sensors = cp.array([[2, 18, 9], [5, 16, 1], [7, 10, 12]], dtype=cp.int32)
        observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
        nodes = [(1, 5, 7), (2, 3, 4), (18, 16, 14), (9, 9, 8), (4, 1, 2), (10, 2, 13)]
        self._check(sim, indicator, l2_misfit(observed), source, sensors, nodes=nodes)

    def test_the_fused_backward_is_the_separate_gradient_kernel(self):
        # reconstruction_sensitivity still pairs whole triplets in gradient_kernel
        for sim in (_scalar(order=4, boundary=Dirichlet), _acoustic(order=8)):
            indicator = self._random(sim, 0.5, 0.5)
            source = _source(sim, 4.0, (11, 9))
            second = cp.array([[17], [14]], dtype=cp.int32)
            source = Source(
                cp.concatenate((source.position, second), axis=1),
                cp.concatenate((source.signal, 0.5 * source.signal[::-1]), axis=1),
            )
            # one sensor on a source, one on the wall
            sensors = cp.array([[11, 1, 20], [9, 5, 20]], dtype=cp.int32)
            objective = l2_misfit(cp.zeros((sim.N, 3), dtype=sim.dtype))
            fused = sensitivity(sim, source, indicator, sensors, objective)[1]
            separate = reconstruction_sensitivity(
                sim, source, indicator, sensors, objective
            )[1]
            for name in ("mass", "stiff"):
                error = cp.abs(fused[name] - separate[name]).max()
                error = float(error / cp.abs(separate[name]).max())
                self.assertLess(error, 1e-12, f"{name} off by {error:.2e}")


@unittest.skipUnless(ON_GPU, "needs a CUDA device")
class RecordedTest(unittest.TestCase):
    def test_the_recorded_forward_is_the_launched_one_bit_for_bit(self):
        # 53 steps: graphed chunks of whole blocks, then a few launched one by one
        mixed = ((Neumann, Dirichlet), (Dirichlet, Neumann))
        Nx, dx = (37, 45), (0.1, 0.1)
        n = np.asarray(Nx)
        rows = [(2, n[1] // 2), (n[0] // 2, n[1] - 3), n // 3]
        sensors = cp.asarray(np.stack([n - 3, (2, 2), n // 2]).T, dtype=cp.int32)
        for order, boundary in itertools.product((2, 4), (None, mixed)):
            sim = ScalarWave(
                Nx,
                dx,
                53,
                0.5 * stable_dt(dx, 1.0, order),
                (4, 32),
                space_order=order,
                boundary=boundary,
                wavespeed=1.0,
                density=1.0,
            )
            rng = np.random.default_rng(order)
            signal = cp.asarray(rng.standard_normal((sim.N, 3)), dtype=sim.dtype)
            source = Source(cp.asarray(np.stack(rows).T, dtype=cp.int32), signal)
            indicator = cp.asarray(
                0.5 + 0.5 * rng.random(sim.Nx_padded), dtype=sim.dtype
            )
            objective = l2_misfit(cp.zeros((sim.N, 3), dtype=sim.dtype))
            mat = sim.build_materials(indicator)
            self.assertIsNotNone(sim.define_recorded_step(mat, source))
            recorded = sensitivity(sim, source, indicator, sensors, objective)
            launched = lambda *args: None
            with mock.patch.object(ScalarWave, "define_recorded_step", launched):
                plain = sensitivity(sim, source, indicator, sensors, objective)
            self.assertEqual(recorded[0], plain[0])
            self.assertTrue(bool(cp.array_equal(recorded[2], plain[2])))
            for name in plain[1]:
                same = cp.array_equal(recorded[1][name], plain[1][name])
                self.assertTrue(bool(same), (order, name))


class PmlTest(unittest.TestCase):
    def _rows(self, sim, rows):
        # a vector unknown takes the component row first, one per column
        if sim.ncomp > 1:
            rows = [[k % sim.ncomp for k in range(len(rows[0]))], *rows]
        return cp.ascontiguousarray(cp.array(rows), dtype=cp.int32)

    def _shot(self, sim):
        t = np.arange(sim.N) * sim.dt
        signal = ricker(t, 1.0, 6.0) / np.prod(sim.dx)
        position = self._rows(sim, [[9, 12], [10, 25], [20, 14]][: sim.ndim])
        columns = np.stack((signal, -0.6 * signal), axis=1)
        return Source(position, cp.asarray(columns, dtype=sim.dtype))

    def _case(self, sim):
        source = self._shot(sim)
        # one sensor deep in a corner of the layer, one on its front
        rows = [[8, 20, 29, 4], [7, 15, 28, 3], [9, 16, 7, 3]]
        sensors = self._rows(sim, rows[: sim.ndim])
        base = 0.2 if isinstance(sim, AcousticWave) else 1.0
        rng = np.random.default_rng(0)
        indicator = cp.asarray(base + 0.3 * rng.random(sim.Nx_padded), dtype=sim.dtype)
        observed = simulate(sim, source, indicator, sensors)[1] * 0.7
        objective = l2_misfit(observed)

        def cost_of():
            return objective(simulate(sim, source, indicator, sensors)[1])[0]

        return source, sensors, indicator, objective, cost_of

    def _cases(self):
        yield "order 2", _matched()
        mixed = ((Dirichlet, Neumann), (Neumann, Dirichlet))
        yield "order 4 mixed", _matched(4, boundary=mixed, faces=(0, 3))
        yield "order 8 Dirichlet", _matched(8, boundary=Dirichlet)
        yield "acoustic order 4", _matched(4, kind="acoustic")
        yield "3D order 4", _matched(4, boundary=Dirichlet, ndim=3, N=100)
        yield "elastic order 2", _matched(2, kind="elastic", boundary=Clamped)
        mixed = ((Clamped, Traction), (Traction, Clamped))
        yield "elastic order 4 mixed", _matched(4, "elastic", mixed, faces=(0, 3))
        yield "elastic 3D order 4", _matched(4, "elastic", Clamped, ndim=3, N=100)
        yield "anisotropic", _matched(2, "anisotropic", Clamped)
        yield "anisotropic mixed", _matched(2, "anisotropic", mixed, faces=(0, 3))
        yield "anisotropic 3D", _matched(2, "anisotropic", Clamped, ndim=3, N=100)
        yield "maxwell order 4", _matched(4, kind="maxwell")
        mixed = ((Conductor, Magnetic), (Magnetic, Conductor), (Conductor, Magnetic))
        yield "maxwell 3D order 2 mixed", _matched(2, "maxwell", mixed, ndim=3, N=100)

    def test_the_source_gradient_matches_finite_differences(self):
        for name, sim in self._cases():
            with self.subTest(case=name):
                source, sensors, indicator, objective, cost_of = self._case(sim)
                _, gradient, _, _ = source_sensitivity(
                    sim, source, indicator, sensors, objective
                )
                entries = [(0, 0), (11, 1), (30, 0), (61, 1)]
                reference = _finite_difference(cost_of, source.signal, entries, h=1e-2)
                adjoint = np.array([float(gradient[e]) for e in entries])
                error = np.max(np.abs(adjoint - reference)) / np.max(np.abs(reference))
                self.assertLess(error, 1e-8, f"source gradient off by {error:.2e}")

    def test_the_material_gradient_matches_finite_differences_outside_the_layer(self):
        for name, sim in self._cases():
            with self.subTest(case=name):
                source, sensors, indicator, objective, cost_of = self._case(sim)
                _, grads, _, _ = sensitivity(sim, source, indicator, sensors, objective)
                gradient = _combine(sim, grads, indicator)
                nodes = [(7, 7, 7), (8, 20, 9), (15, 15, 15), (30, 7, 16)]
                nodes = [n[: sim.ndim] for n in nodes]
                reference = _finite_difference(cost_of, indicator, nodes, h=1e-6)
                adjoint = np.array([float(gradient[n]) for n in nodes])
                error = np.max(np.abs(adjoint - reference)) / np.max(np.abs(reference))
                self.assertLess(error, 1e-7, f"material gradient off by {error:.2e}")

    def test_the_layer_is_frozen_out_of_the_gradient(self):
        sim = _matched(4)
        source, sensors, indicator, objective, _ = self._case(sim)
        _, grads, _, _ = sensitivity(sim, source, indicator, sensors, objective)
        layer = pml_nodes(sim)
        for field in grads.values():
            self.assertEqual(float(cp.abs(field[layer]).max()), 0.0)
            self.assertGreater(float(cp.abs(field[~layer]).max()), 0.0)

    def test_reconstruction_matches_sensitivity_at_round_off(self):
        for name, sim in self._cases():
            with self.subTest(case=name):
                source, sensors, indicator, objective, _ = self._case(sim)
                exact = sensitivity(sim, source, indicator, sensors, objective)[1]
                rebuilt, info = reconstruction_sensitivity(
                    sim, source, indicator, sensors, objective
                )[1::2]
                self.assertGreater(info["strip"], 0)
                for key in exact:
                    # a uniform permeability leaves the maxwell stiffness gradient zero
                    scale = max(float(cp.abs(exact[key]).max()), 1e-300)
                    error = float(cp.abs(rebuilt[key] - exact[key]).max()) / scale
                    self.assertLess(error, 1e-12, f"{key} off by {error:.2e}")

    def test_spectral_matches_sensitivity_through_an_open_domain(self):
        frequencies = (5.0, 7.0)
        # an open 2D domain keeps an algebraic tail, so the run is long
        sim = _matched(4, N=4800)
        source, sensors, indicator, _, _ = self._case(sim)
        objective = intensity(sim, frequencies)
        reference = sensitivity(sim, source, indicator, sensors, objective)[1]
        _, spectral, _, info = spectral_sensitivity(
            sim, source, indicator, sensors, objective, frequencies
        )
        a, b = _combine(sim, spectral, indicator), _combine(sim, reference, indicator)
        rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
        self.assertLess(info["decay"], 1e-3)
        self.assertLess(rel, 1e-3, f"relative difference {rel:.3e}")

    def test_superposition_refuses_a_pml(self):
        sim = _matched()
        source, sensors, indicator, objective, _ = self._case(sim)
        with self.assertRaises(NotImplementedError):
            superposition_sensitivity(sim, source, indicator, sensors, objective)


class TransposeTest(unittest.TestCase):
    def _sim(self, ndim, order, faces, kind):
        Nx = {1: (41,), 2: (37, 29), 3: (27, 23, 21)}[ndim]
        dx = (0.1,) * ndim
        threads = {1: (64,), 2: (4, 32), 3: (2, 4, 32)}[ndim]
        mixed = tuple((Dirichlet, Neumann)[:: 1 - 2 * (d % 2)] for d in range(ndim))
        boundary = {"Neumann": Neumann, "Dirichlet": Dirichlet, "mixed": mixed}[faces]
        dt = 0.3 * stable_dt(dx, 1.0, order)
        common = dict(precision="float64", space_order=order, boundary=boundary)
        if kind == "scalar":
            return ScalarWave(
                Nx, dx, 1, dt, threads, wavespeed=1.0, density=1.0, **common
            )
        return AcousticWave(
            Nx, dx, 1, dt, threads, rho1=1.0, rho2=3.0, kappa1=1.0, kappa2=5.0, **common
        )

    def _error(self, sim):
        rng = np.random.default_rng(0)
        indicator = cp.asarray(0.2 + rng.random(sim.Nx_padded), dtype=sim.dtype)
        mat = sim.build_materials(indicator)
        kernels = compile_kernels(sim)
        step = sim.define_step(kernels, mat)
        adjoint_step = sim.define_adjoint_step(
            kernels, compile_kernels(sim, sim.sensitivity_path), mat
        )
        bc_step = define_boundary(sim, kernels)
        mask = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
        mask[tuple(slice(1, n - 1) for n in sim.Nx)] = 1.0
        u, p = (cp.asarray(rng.standard_normal(sim.Nx_padded)) * mask for _ in "up")
        bc_step(u)
        bc_step(p)  # whatever lands on lambda's ghosts must not matter
        zero = cp.zeros_like(u)
        Au = step(zero, u, cp.zeros_like(u)) - 2 * u
        Ap = adjoint_step(zero, p, cp.zeros_like(p)) - 2 * p
        Wm = apply_cell_weights(sim, mask.copy()) / sim.inverse_inertia(indicator)
        scale = float(cp.sqrt(cp.sum(Wm * Ap**2) * cp.sum(Wm * u**2)))
        return abs(float(cp.sum(Wm * Ap * u) - cp.sum(Wm * p * Au))) / scale

    def test_the_fused_adjoint_step_ignores_the_ghosts_of_lambda(self):
        # so sensitivity() steps lambda without a refill; a zero tap may still read one
        for ndim, order, faces, kind in itertools.product(
            (1, 2, 3),
            (2, 4, 8),
            ("Neumann", "Dirichlet", "mixed"),
            ("scalar", "acoustic"),
        ):
            sim = self._sim(ndim, order, faces, kind)
            rng = np.random.default_rng(1)
            indicator = cp.asarray(0.2 + rng.random(sim.Nx_padded), dtype=sim.dtype)
            mat = sim.build_materials(indicator)
            kernels = compile_kernels(sim, sim.sensitivity_path)
            inner = tuple(slice(1, n - 1) for n in sim.Nx)
            u1, l1 = (cp.asarray(rng.standard_normal(sim.Nx_padded)) for _ in "ul")
            outputs = []
            for scale in (0.0, 1e3):
                poisoned = scale * (1 + cp.asarray(rng.random(sim.Nx_padded)))
                poisoned[inner] = l1[inner]
                l0, grads = cp.zeros_like(l1), sim.gradient_fields(mat)
                sim.define_adjoint_gradient(kernels, mat, grads)(l0, poisoned, u1)
                outputs.append([l0[inner], *grads.values()])
            for a, b in zip(*outputs):
                self.assertTrue(bool(cp.array_equal(a, b)), (ndim, order, faces, kind))

    def test_one_adjoint_step_is_the_transpose_of_one_forward_step(self):
        for ndim, orders in ((1, (2, 4)), (2, (2, 4, 8, 16)), (3, (2, 4))):
            for order in orders:
                for faces in ("Neumann", "Dirichlet", "mixed"):
                    for kind in ("scalar", "acoustic"):
                        with self.subTest(
                            ndim=ndim, space_order=order, faces=faces, kind=kind
                        ):
                            error = self._error(self._sim(ndim, order, faces, kind))
                            self.assertLess(error, 1e-12, f"off by {error:.2e}")


class SuperpositionTest(unittest.TestCase):
    def _both(self, sim, frequency, base, scale=1.0):
        source, sensors, indicator, objective = _problem(sim, frequency, base)
        reference = sensitivity(sim, source, indicator, sensors, objective)
        superposed = superposition_sensitivity(
            sim, source, indicator, sensors, objective, scale=scale
        )
        return reference, superposed, sim

    def _cases(self):
        return (
            ("scalar", _scalar(N=150, res=40), 5.0, 1.0),
            ("acoustic", _acoustic(N=150, res=40), 400.0, 0.4),
        )

    def test_cost_and_traces_match_exactly(self):
        # the same forward simulation, so only the gradient path differs
        for name, sim, freq, base in self._cases():
            with self.subTest(formulation=name):
                (c0, _, t0, _), (c1, _, t1, _), _ = self._both(sim, freq, base)
                self.assertEqual(c0, c1)
                self.assertTrue(bool(cp.all(t0 == t1)))

    def test_gradient_agrees_with_the_exact_adjoint(self):
        # a different discretisation of the same sensitivity, so directions agree
        for name, sim, freq, base in self._cases():
            with self.subTest(formulation=name):
                (_, gr, _, _), (_, g, _, _), _ = self._both(sim, freq, base)
                rel, cos = _discrepancy(sim, _combine(sim, g), _combine(sim, gr))
                self.assertLess(rel, 0.25, f"{name}: relative difference {rel:.3e}")
                self.assertGreater(cos, 0.98, f"{name}: cosine {cos:.6f}")

    def test_the_fused_step_is_the_separate_frechet_kernel(self):
        for name, sim, freq, base in self._cases():
            with self.subTest(formulation=name):
                separate = replace(sim)
                separate.fuses_superposition = False
                source, sensors, indicator, objective = _problem(sim, freq, base)
                runs = [
                    superposition_sensitivity(s, source, indicator, sensors, objective)
                    for s in (sim, separate)
                ]
                for field in ("mass", "stiff"):
                    a, b = runs[0][1][field], runs[1][1][field]
                    error = float(cp.abs(a - b).max() / cp.abs(b).max())
                    # 1e-10: the cancellation magnifies the factor's last bit
                    self.assertLess(error, 1e-10, f"{name} {field} off by {error:.2e}")

    def test_it_is_a_descent_direction(self):
        # what an optimizer needs: stepping against it must reduce the forward cost
        sim = _scalar(N=150, res=40)
        source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
        cost, grads, _, _ = superposition_sensitivity(
            sim, source, indicator, sensors, objective
        )
        gradient = _combine(sim, grads)

        def cost_of(field):
            return objective(simulate(sim, source, field, sensors=sensors)[1])[0]

        step = 1e-3 / float(cp.max(cp.abs(gradient)))
        self.assertLess(cost_of(indicator - step * gradient), cost)
        # and the directional derivative has the sign the gradient claims
        forward = (cost_of(indicator + step * gradient) - cost) / step
        self.assertGreater(forward, 0.0)

    def test_it_converges_to_the_exact_adjoint(self):
        # a discretization difference, so it has to shrink under refinement
        errors = []
        for res, steps in ((40, 74), (80, 154)):
            (_, gr, _, _), (_, g, _, _), sim = self._both(
                _scalar(N=steps, res=res), 5.0, 1.0
            )
            rel, _ = _discrepancy(sim, _combine(sim, g), _combine(sim, gr))
            errors.append(rel)
        self.assertLess(errors[1], 0.6 * errors[0], f"not converging: {errors}")

    def test_cancellation_diagnostic_tracks_the_scale(self):
        # the cancellation must scale as 1/k, which is what makes a bad scale visible
        sim = _scalar(N=150, res=40)
        source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
        args = (sim, source, indicator, sensors, objective)
        loose = superposition_sensitivity(*args, scale=1.0)[3]["cancellation"]
        tight = superposition_sensitivity(*args, scale=1e-2)[3]["cancellation"]
        self.assertAlmostEqual(tight / loose, 100.0, delta=1.0)

    @unittest.skipUnless(ON_GPU, "reads cupy's memory pool")
    def test_memory_does_not_grow_with_the_number_of_steps(self):
        # the whole point: the standard adjoint stores N + 2 fields, this stores 3
        pool = cp.get_default_memory_pool()
        peaks = {}
        # big enough that the grids dominate the (N, sensors) arrays
        for steps in (100, 800):
            for name, run in (
                ("standard", sensitivity),
                ("superposition", superposition_sensitivity),
            ):
                pool.free_all_blocks()
                sim = _scalar(N=steps, res=192, precision="float32")
                source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
                run(sim, source, indicator, sensors, objective)
                peaks[name, steps] = pool.total_bytes()
                pool.free_all_blocks()

        # 8x the steps must not measurably move the superposition footprint...
        self.assertLess(peaks["superposition", 800] / peaks["superposition", 100], 1.2)
        # ...while it moves the standard one by close to the same factor
        self.assertGreater(peaks["standard", 800] / peaks["standard", 100], 5.0)

    def test_a_sensor_on_the_source_still_gives_the_right_gradient(self):
        # a co-located source and receiver: two contributions, one node, one launch
        sim = _scalar(N=150, res=40)
        source, sensors, indicator, _ = _problem(sim, 5.0, 1.0)
        shared = cp.concatenate((source.position, sensors[:, 2:]), axis=1)
        objective = l2_misfit(cp.zeros((sim.N, shared.shape[1]), dtype=sim.dtype))

        _, grads, _, _ = superposition_sensitivity(
            sim, source, indicator, shared, objective
        )
        _, grads_ref, _, _ = sensitivity(sim, source, indicator, shared, objective)
        rel, cos = _discrepancy(sim, _combine(sim, grads), _combine(sim, grads_ref))
        self.assertLess(rel, 0.25, f"relative difference {rel:.3e}")
        self.assertGreater(cos, 0.98, f"cosine {cos:.6f}")

    def test_damping_is_refused(self):
        sim = _scalar(N=150, res=40)
        source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
        with self.assertRaises(NotImplementedError):
            superposition_sensitivity(
                _damp(sim, indicator, 0.02), source, indicator, sensors, objective
            )

    def test_sensors_on_a_ghost_node_are_refused(self):
        sim = _scalar(N=150, res=40)
        source, _, indicator, objective = _problem(sim, 5.0, 1.0)
        ghost = cp.array([[sim.Nx[0] - 1], [5]], dtype=cp.int32)
        with self.assertRaises(ValueError):
            superposition_sensitivity(sim, source, indicator, ghost, objective)


class ReconstructionTest(unittest.TestCase):
    def _both(self, sim):
        source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
        reference = sensitivity(sim, source, indicator, sensors, objective)
        rebuilt = reconstruction_sensitivity(sim, source, indicator, sensors, objective)
        _, valid = reconstruction_nodes(sim, indicator)
        return reference, rebuilt, valid

    def _cases(self):
        return (("lossless", _scalar()), ("sponged", _sponged()))

    def test_cost_and_traces_match_sensitivity(self):
        # the same kernel over the same slots, so the forward values are the same bits
        for name, sim in self._cases():
            with self.subTest(operator=name):
                (c0, _, t0, _), (c1, _, t1, _), _ = self._both(sim)
                self.assertEqual(c0, c1)
                self.assertTrue(bool(cp.all(t0 == t1)))

    def test_the_gradient_is_the_exact_transpose(self):
        for name, sim in self._cases():
            with self.subTest(operator=name):
                (_, gr, _, _), (_, g, _, _), valid = self._both(sim)
                a, b = _combine(sim, g)[valid], _combine(sim, gr)[valid]
                rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
                self.assertLess(rel, 1e-12, f"{name}: relative difference {rel:.3e}")

    def test_the_strip_is_thick_enough_for_a_wide_stencil(self):
        # too thin a strip lets an irreversible node into the stencil, and only there
        for order in (2, 4, 6):
            with self.subTest(space_order=order):
                sim = _sponged(order=order)
                (_, gr, _, _), (_, g, _, _), valid = self._both(sim)
                a, b = _combine(sim, g)[valid], _combine(sim, gr)[valid]
                rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
                self.assertLess(rel, 1e-12, f"order {order}: difference {rel:.3e}")

    def test_valid_covers_the_whole_design_region(self):
        # comparing on `valid` is self-referential, so pin `valid` against `region`
        dx = (1.0 / (NC - 3),) * 2
        region = pad_for_sponge((NC, NC - 2), dx, 5.0 * dx[0])[3]
        for order in (2, 4):
            with self.subTest(space_order=order):
                sim = _sponged(order=order)
                _, valid = reconstruction_nodes(sim, _problem(sim, 5.0, 1.0)[2])
                design = cp.zeros(valid.shape, dtype=cp.bool_)
                design[region] = True
                dropped = int((design & ~valid).sum())
                self.assertEqual(dropped, 0, f"{dropped} design nodes outside valid")

    def test_it_matches_finite_differences_through_a_sponge(self):
        # the check no other variant runs damped: superposition refuses the field
        for order, checkpoints in ((2, None), (4, None), (4, 2)):
            with self.subTest(space_order=order, checkpoints=checkpoints):
                sim = _sponged(order=order)
                source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
                _, grads, _, _ = reconstruction_sensitivity(
                    sim, source, indicator, sensors, objective, checkpoints=checkpoints
                )
                nodes = [(11, 9), (17, 14), (13, 11), (22, 15)]

                def cost():
                    traces = simulate(sim, source, indicator, sensors=sensors)[1]
                    return objective(traces)[0]

                reference = _finite_difference(cost, indicator, nodes)
                gradient = _combine(sim, grads)
                for node, expected in zip(nodes, reference):
                    self.assertAlmostEqual(
                        float(gradient[node]) / expected,
                        1.0,
                        delta=1e-4,
                        msg=f"node {node}",
                    )

    def test_a_closed_lossless_domain_needs_no_strip(self):
        # nothing is irreversible, so the reverse march runs on the two seeds alone
        sim = _scalar()
        (_, gr, _, _), (_, g, _, info), _ = self._both(sim)
        self.assertEqual(info["strip"], 0)
        rel, _ = _discrepancy(sim, _combine(sim, g), _combine(sim, gr))
        self.assertLess(rel, 1e-12, f"relative difference {rel:.3e}")

    @unittest.skipUnless(ON_GPU, "reads cupy's memory pool")
    def test_memory_grows_with_the_strip_not_the_grid(self):
        # the point: the strip is a ring of nodes where the history is a grid of them
        pool = cp.get_default_memory_pool()
        peaks = {}
        for steps in (100, 800):
            for name, run in (
                ("standard", sensitivity),
                ("reconstruction", reconstruction_sensitivity),
            ):
                pool.free_all_blocks()
                sim = _sponged(N=steps, res=192, precision="float32")
                source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
                run(sim, source, indicator, sensors, objective)
                peaks[name, steps] = pool.total_bytes()
                pool.free_all_blocks()

        self.assertLess(peaks["reconstruction", 800] / peaks["standard", 800], 0.1)
        # 8x the steps moves the ring far less than it moves the grid
        grew = peaks["reconstruction", 800] / peaks["reconstruction", 100]
        self.assertLess(grew, 0.5 * peaks["standard", 800] / peaks["standard", 100])

    def test_a_narrower_strip_trades_exactness_for_memory(self):
        # float32 under float64 is near exact, bfloat16 keeps three digits
        for precision, stored, tolerance in (
            ("float64", "float32", 1e-6),
            ("float64", "bfloat16", 1e-2),
            ("float32", "bfloat16", 1e-2),
        ):
            with self.subTest(precision=precision, strip_dtype=stored):
                sim = _sponged(precision=precision)
                source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
                _, reference, _, _ = sensitivity(
                    sim, source, indicator, sensors, objective
                )
                _, grads, _, _ = reconstruction_sensitivity(
                    sim, source, indicator, sensors, objective, strip_dtype=stored
                )
                _, valid = reconstruction_nodes(sim, indicator)
                a = _combine(sim, grads)[valid]
                b = _combine(sim, reference)[valid]
                rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
                self.assertLess(rel, tolerance, f"relative difference {rel:.3e}")

    def test_a_strip_dtype_no_narrower_is_refused(self):
        sim = _sponged(precision="float32")
        source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
        with self.assertRaises(ValueError):
            reconstruction_sensitivity(
                sim, source, indicator, sensors, objective, strip_dtype="float32"
            )

    def test_a_fully_damped_simulation_is_refused(self):
        # too strong to reverse everywhere, so there is nothing to rebuild from
        sim = _scalar()
        source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
        with self.assertRaises(ValueError):
            reconstruction_sensitivity(
                _damp(sim, indicator, 0.3), source, indicator, sensors, objective
            )

    def test_a_weak_damping_everywhere_is_run_backwards(self):
        for precision, tolerance in (("float64", 1e-12), ("float32", 1e-5)):
            with self.subTest(precision=precision):
                sim = _scalar(precision=precision)
                source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
                sim = _damp(sim, indicator, 0.002)
                (_, gr, _, _), (_, g, _, info), valid = self._both(sim)
                self.assertEqual(info["strip"], 0)
                self.assertEqual(int(valid.sum()), (sim.Nx[0] - 2) * (sim.Nx[1] - 2))
                a, b = _combine(sim, g)[valid], _combine(sim, gr)[valid]
                rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
                self.assertLess(rel, tolerance, f"relative difference {rel:.3e}")

    def _checkpointed(self):
        # a step past a multiple of the segment leaves a last segment one step long
        yield "sponge", _sponged(beta=0.2, N=127), _problem
        yield "pml", _matched(4), _problem
        yield "elastic pml", _matched(2, "elastic", Clamped), PmlTest()._case

    def test_checkpoints_keep_the_exact_transpose(self):
        for name, sim, problem in self._checkpointed():
            args = problem(sim)[:4] if problem is not _problem else problem(sim, 5.0, 1.0)
            source, sensors, indicator, objective = args
            reference = sensitivity(sim, source, indicator, sensors, objective)[1]
            for checkpoints in (0, 1, 2, 64):
                with self.subTest(case=name, checkpoints=checkpoints):
                    _, grads, _, info = reconstruction_sensitivity(
                        sim, source, indicator, sensors, objective,
                        checkpoints=checkpoints,
                    )
                    segments = -(-sim.N // info["segment"])
                    self.assertGreater(segments, 4)
                    _, valid = reconstruction_nodes(sim, indicator, info["segment"])
                    for key in reference:
                        a, b = grads[key][..., valid], reference[key][..., valid]
                        rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
                        self.assertLess(rel, 1e-12, f"{key} off by {rel:.3e}")
                    self.assertLess(info["drift"], 1e-10)
                    if checkpoints >= segments:
                        self.assertLess(info["sweeps"], 2.0)

    @unittest.skipUnless(ON_GPU, "reads cupy's memory pool")
    def test_checkpoint_memory_does_not_grow_with_the_number_of_steps(self):
        # only the traces still grow with N, which every variant records
        pool = cp.get_default_memory_pool()
        peaks = {}
        for steps in (200, 1600):
            for checkpoints in (None, 4):
                pool.free_all_blocks()
                sim = _sponged(N=steps, res=192, beta=0.3, precision="float32")
                source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
                base = pool.total_bytes()
                reconstruction_sensitivity(
                    sim, source, indicator, sensors, objective, checkpoints=checkpoints
                )
                peaks[steps, checkpoints] = pool.total_bytes() - base
                pool.free_all_blocks()
        grew = {c: peaks[1600, c] - peaks[200, c] for c in (None, 4)}
        self.assertLess(grew[4], 0.1 * grew[None])


class CheckpointScheduleTest(unittest.TestCase):
    def test_every_segment_is_reversed_once_from_its_own_start(self):
        for segments in (1, 2, 7, 40):
            for slots in (0, 1, 3, 50):
                with self.subTest(segments=segments, slots=slots):
                    held, at, leaves, reached = {0}, None, [], 0
                    for action, *k in checkpoint_schedule(segments, slots):
                        if action == "restore":
                            self.assertIn(k[0], held)
                            at = k[0]
                        elif action == "advance":
                            self.assertEqual(at, k[0])
                            if not leaves:
                                # the first sweep marches every step in order
                                self.assertEqual(k[0], reached)
                                reached = k[1]
                            at = k[1]
                        elif action == "store":
                            held.add(k[0])
                            self.assertLessEqual(len(held) - 1, slots)
                        elif action == "drop":
                            held.remove(k[0])
                        else:
                            self.assertEqual(at, k[0])
                            if not leaves:
                                self.assertEqual(k[0], reached)
                            leaves.append(k[0])
                            at = None
                    self.assertEqual(leaves, list(range(segments))[::-1])


class DampingGradientTest(unittest.TestCase):
    def _problem(self, order):
        sim = _scalar(order=order)
        rng = np.random.RandomState(0)
        indicator = cp.asarray(1.0 + 0.3 * rng.rand(*sim.Nx_padded)).astype(sim.dtype)
        damping = cp.asarray(2.0 + rng.rand(*sim.Nx_padded)).astype(sim.dtype)
        sim = replace(sim, damping=damping, gradients=("damping",))
        source = _source(sim, 4.0, (5, 14))
        hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
        # one sensor on the source, where the adjoint load adds its share apart
        sensors = cp.array([[1, hi0, 5, 11], [5, hi1, 14, hi1]], dtype=cp.int32)
        observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
        return sim, source, indicator, sensors, l2_misfit(observed)

    def test_it_matches_finite_differences(self):
        for order in (2, 4):
            sim, source, indicator, sensors, objective = self._problem(order)
            hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
            nodes = [(1, 12), (hi0, 12), (1, 1), (11, 9), (5, 14), (2, 7), (8, hi1)]

            def cost_of():
                traces = simulate(sim, source, indicator, sensors=sensors)[1]
                return objective(traces)[0]

            reference = _finite_difference(cost_of, sim.damping, nodes, h=1e-6)
            for variant in (sensitivity, reconstruction_sensitivity):
                with self.subTest(order=order, variant=variant.__name__):
                    grads = variant(sim, source, indicator, sensors, objective)[1]
                    got = np.array([float(grads["damping"][n]) for n in nodes])
                    error = np.abs(got - reference).max() / np.abs(reference).max()
                    self.assertLess(error, 1e-6)

    def test_the_material_gradients_are_those_of_a_run_without_it(self):
        sim, source, indicator, sensors, objective = self._problem(4)
        plain = replace(sim, gradients=())
        for variant in (sensitivity, reconstruction_sensitivity):
            with self.subTest(variant=variant.__name__):
                a = variant(sim, source, indicator, sensors, objective)[1]
                b = variant(plain, source, indicator, sensors, objective)[1]
                self.assertEqual(set(a) - set(b), {"damping"})
                for name in b:
                    self.assertTrue(bool(cp.array_equal(a[name], b[name])), name)

    def test_the_spectral_variant_matches_sensitivity_once_the_fields_decay(self):
        sim = replace(_scalar(), N=900)
        source, sensors, indicator, _ = _problem(sim, 5.0, 1.0)
        sim = replace(_damp(sim, indicator, 0.02), gradients=("damping",))
        frequencies = (5.0, 7.0)
        objective = intensity(sim, frequencies)
        args = (sim, source, indicator, sensors, objective)
        a = spectral_sensitivity(*args, frequencies)[1]["damping"]
        b = sensitivity(*args)[1]["damping"]
        rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
        self.assertLess(rel, 1e-5)

    def test_only_a_field_the_sim_sets_can_be_named(self):
        sim = _scalar(N=1)
        for names in (("damping",), ("attenuation",), ("stiff",)):
            with self.subTest(names=names), self.assertRaises(ValueError):
                replace(sim, gradients=names)


class SpectralTest(unittest.TestCase):
    frequencies = (5.0, 7.0)

    def _both(self, sim, steps=900, beta=0.02, region=None):
        sim = replace(sim, N=steps)
        source, sensors, indicator, _ = _problem(sim, 5.0, 1.0)
        sim = _damp(sim, indicator, beta)
        objective = intensity(sim, self.frequencies)
        reference = sensitivity(sim, source, indicator, sensors, objective)
        spectral = spectral_sensitivity(
            sim, source, indicator, sensors, objective, self.frequencies, region
        )
        return sim, indicator, reference, spectral

    def test_it_matches_sensitivity_once_the_fields_decay(self):
        for name, sim in (
            ("scalar", _scalar()),
            ("scalar order 4", _scalar(order=4)),
        ):
            with self.subTest(operator=name):
                sim, indicator, (c0, g0, _, _), (c1, g1, _, info) = self._both(sim)
                self.assertEqual(c0, c1)
                a, b = _combine(sim, g1, indicator), _combine(sim, g0, indicator)
                rel = float(cp.linalg.norm(a - b) / cp.linalg.norm(b))
                self.assertLess(info["decay"], 1e-5)
                self.assertLess(rel, 1e-5, f"{name}: relative difference {rel:.3e}")

    def test_a_region_keeps_the_gradient_inside_it(self):
        region = cp.zeros(_scalar().Nx_padded, dtype=cp.bool_)
        region[10:20, 8:16] = True
        sim, indicator, _, (_, whole, _, _) = self._both(_scalar())
        _, _, _, (_, part, _, _) = self._both(_scalar(), region=region)
        a, b = _combine(sim, part, indicator), _combine(sim, whole, indicator)
        rel = float(cp.linalg.norm(a[region] - b[region]) / cp.linalg.norm(b[region]))
        self.assertLess(rel, 1e-12, f"relative difference {rel:.3e}")
        self.assertEqual(float(cp.abs(a[~region]).max()), 0.0)

    def test_a_run_that_has_not_decayed_warns(self):
        with self.assertWarns(RuntimeWarning):
            self._both(_scalar(), steps=300, beta=0.002)

    def test_a_cost_off_the_spectrum_is_refused(self):
        sim = replace(_scalar(), N=600)
        source, sensors, indicator, objective = _problem(sim, 5.0, 1.0)
        with self.assertRaises(ValueError):
            spectral_sensitivity(
                sim, source, indicator, sensors, objective, self.frequencies
            )


class SourceGradientTest(unittest.TestCase):
    def _nodes(self, sim):
        # wall, corner and interior, so a misweighting cannot hide in a global factor
        hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
        return cp.array([[1, hi0, 9], [7, hi1, 11]], dtype=cp.int32)

    def _sensors(self, sim):
        hi0, hi1 = sim.Nx[0] - 2, sim.Nx[1] - 2
        return cp.array([[1, hi0, hi0, 11], [5, hi1, 9, hi1]], dtype=cp.int32)

    def _shot(self, sim, frequency):
        t = np.linspace(0, (sim.N - 1) * sim.dt, sim.N)
        signal = ricker(t, 1.0, frequency) / np.prod(sim.dx)
        # a scaling per column, so one column cannot stand in for another
        columns = signal[:, None] * np.array([1.0, 0.4, -0.7])
        position = self._nodes(sim)
        return Source(position, cp.asarray(columns, dtype=sim.dtype))

    def _check(self, sim, indicator, objective, source, sensors, tol=1e-8):
        cost, gradient, _, _ = source_sensitivity(
            sim, source, indicator, sensors, objective
        )

        def cost_of():
            return objective(simulate(sim, source, indicator, sensors=sensors)[1])[0]

        self.assertGreater(
            abs(cost_of()), 1e-9, "the sensors record essentially nothing"
        )
        self.assertAlmostEqual(cost / cost_of(), 1.0, places=10, msg="forward mismatch")

        # late steps are excluded: their adjoint has not reached the source yet
        entries = [(0, 0), (4, 1), (11, 2), (30, 0), (55, 1), (70, 2)]
        reference = _finite_difference(cost_of, source.signal, entries, h=1e-2)
        adjoint = np.array([float(gradient[e]) for e in entries])
        scale = max(np.max(np.abs(reference)), 1e-30)
        error = np.max(np.abs(adjoint - reference)) / scale
        self.assertLess(error, tol, f"source gradient off by {error:.2e}")

    def _random(self, sim, base, spread):
        uniform = cp.asarray(np.random.RandomState(0).rand(*sim.Nx_padded))
        return (base + spread * uniform).astype(sim.dtype)

    def test_scalar_source_gradient_matches_finite_differences(self):
        sim = _scalar()
        indicator = self._random(sim, 1.0, 0.3)
        source = self._shot(sim, 4.0)
        sensors = self._sensors(sim)
        observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
        self._check(sim, indicator, l2_misfit(observed), source, sensors)

    def test_high_order_source_gradient_matches_finite_differences(self):
        for order in (4, 8):
            with self.subTest(space_order=order):
                sim = _scalar(order=order)
                indicator = self._random(sim, 1.0, 0.5)
                source = self._shot(sim, 4.0)
                sensors = self._sensors(sim)
                observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
                self._check(sim, indicator, l2_misfit(observed), source, sensors)

    def test_acoustic_source_gradient_matches_finite_differences(self):
        # the one thing the parametrization changes here is source_factor
        sim = _acoustic()
        indicator = self._random(sim, 0.3, 0.3)
        source = self._shot(sim, 400.0)
        sensors = self._sensors(sim)
        observed = simulate(sim, source, indicator, sensors=sensors)[1] * 0.7
        self._check(sim, indicator, l2_misfit(observed), source, sensors)

    def test_damped_source_gradient_matches_finite_differences(self):
        for name, lossless_sim, base, hz in (
            ("scalar", _scalar(), 1.0, 4.0),
            ("acoustic", _acoustic(), 0.3, 400.0),
        ):
            with self.subTest(formulation=name):
                indicator = self._random(lossless_sim, base, 0.3)
                source = self._shot(lossless_sim, hz)
                sensors = self._sensors(lossless_sim)
                sim = _damp(lossless_sim, indicator, 0.02)
                quiet = simulate(sim, source, indicator, sensors=sensors)[1]
                self._check(sim, indicator, l2_misfit(quiet * 0.7), source, sensors)

    def test_the_coordinate_path_matches_finite_differences(self):
        # point_source and collect_source, the pair a driver differentiates through
        sim = _scalar()
        indicator = self._random(sim, 1.0, 0.3)
        sensors = self._sensors(sim)
        coords = [(0.31, 0.42)]  # off-node, so every corner weight is exercised
        t = np.linspace(0, (sim.N - 1) * sim.dt, sim.N)
        signal = cp.asarray(ricker(t, 1.0, 4.0), dtype=sim.dtype)
        observed = (
            simulate(
                sim, point_source(sim, coords, signal), indicator, sensors=sensors
            )[1]
            * 0.7
        )
        objective = l2_misfit(observed)

        def cost_of():
            source = point_source(sim, coords, signal)
            return objective(simulate(sim, source, indicator, sensors=sensors)[1])[0]

        _, columns, _, _ = source_sensitivity(
            sim, point_source(sim, coords, signal), indicator, sensors, objective
        )
        gradient = collect_source(sim, coords, columns)

        steps = [0, 4, 11, 30, 55, 70]
        reference = _finite_difference(cost_of, signal, steps, h=1e-5)
        adjoint = np.array([float(gradient[n, 0]) for n in steps])
        scale = max(np.max(np.abs(reference)), 1e-30)
        error = np.max(np.abs(adjoint - reference)) / scale
        self.assertLess(error, 1e-8, f"coordinate gradient off by {error:.2e}")

    def test_a_source_on_a_ghost_node_is_refused(self):
        sim = _scalar()
        indicator = self._random(sim, 1.0, 0.3)
        sensors = self._sensors(sim)
        source = Source(
            cp.array([[0], [9]], dtype=cp.int32),
            cp.zeros((sim.N, 1), dtype=sim.dtype),
        )
        with self.assertRaises(ValueError):
            source_sensitivity(sim, source, indicator, sensors, l2_misfit(0.0))


if __name__ == "__main__":
    unittest.main()
