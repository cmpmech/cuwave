"""Isotropic elasticity on a staggered grid, a sibling of `PressureWave` on the same march.

Component `c` lives half a node up its own axis, so every strain lands on a natural
point: the normal strains on the nodes, the shear `(k, l)` half a node up both of its
axes. Each is a pure per-axis staggered difference, which is what carries the cross
terms a per-axis flux cannot and keeps the cost linear in the stencil radius, where the
cell gather of `AnisotropicElasticWave` pays `(2r)**(2 ndim)`. The operator is
`-B^T C B` with the material sampled on the stress points, so it stays the exact
transpose at every order. Its walls are the closures of a staggered SBP pair, whose norms
weigh the stress and component points, so the walls keep the interior order.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from .backend import ON_GPU, cp, cpt
from .boundary import Clamped, Traction, face_mask, faces_with
from .stencils import CLOSURES, closure_band, closure_norms, closure_reach
from .wave import (
    PAIRS,
    Blocked,
    LaunchSlots,
    Simulation,
    Source,
    axis_geometry,
    blocked_launches,
    compile_kernels,
    covering_hits,
    flatten_indices,
    grid_block,
    owner_hits,
    pair_average,
    pair_average_adjoint,
    point_average_adjoint,
    tile_counts,
    tile_lists,
)

KERNEL_PATH = Path(__file__).parent / "kernels" / "elastic.cu"
SENSITIVITY_PATH = Path(__file__).parent / "kernels" / "elastic_sensitivity.cu"
FUSED_TILE = ((16, 32), (4, 8, 32))  # in 2D, 3D: the fused step's tile, a thread each
# by radius, candidates (tile, thread rows, steps) a node a thread: the fewest waves
BLOCKED = ((((32, 32), 32, 6), ((32, 32), 32, 4)), (((32, 32), 32, 2),))
BLOCKED_WAVES = (4, 1)  # by radius, the waves of tiles the blocked step pays to
LARGE_BLOCKED = (((32, 64), 16, 4), None)  # by radius, for fields well past L2
LARGE_SMS = 64  # the multiprocessors from which it pays inside L2 too


# -------------------------------------- helpers --------------------------------------
def voigt(ndim: int, lame: float, shear: float, plane: str = "strain") -> npt.NDArray:
    """Isotropic Voigt stiffness matrix, `plane` selecting strain or stress in 2D."""
    if ndim == 1:
        return np.array([[lame + 2.0 * shear]])
    if ndim == 2:
        lam = lame if plane == "strain" else 2.0 * lame * shear / (lame + 2.0 * shear)
        return np.array(
            [
                [lam + 2.0 * shear, lam, 0.0],
                [lam, lam + 2.0 * shear, 0.0],
                [0.0, 0.0, shear],
            ]
        )
    C = np.full((6, 6), 0.0)
    C[:3, :3] = lame
    for i in range(3):
        C[i, i] = lame + 2.0 * shear
        C[3 + i, 3 + i] = shear
    return C


@dataclass(frozen=True)
class Relaxation:
    """Constant Q over a band, for `ElasticWave.relaxation`: a generalized Zener body.

    Both moduli relax alike, so Q_P = Q_S, through `mechanisms` relaxation rates
    log-spaced over `band`, extended by half their spacing past either end, and positive
    weights fitted so that the step holds `quality` there (Emmerich & Korn 1987,
    https://doi.org/10.1190/1.1442386).
    """

    quality: float  # Q of both moduli over the band
    band: tuple[float, float]  # (low, high) frequencies it holds over, cycles per time
    reference: float  # the frequency at which wavespeed_p and wavespeed_s are phase speeds
    mechanisms: int = 3  # relaxation rates, Q within about 1% from 2.5 a decade


class Zener(NamedTuple):
    """The body a `Relaxation` fits, as the step's memory update sees it."""

    rates: npt.NDArray[np.float64]  # (mechanisms,) relaxation rates omega_l, per time
    weights: npt.NDArray[np.float64]  # (mechanisms,) positive weights Y_l
    unrelaxed: float  # M_U over the modulus at the reference, the factor on both Lame


def _warped(frequency: npt.ArrayLike, dt: float) -> npt.NDArray[np.float64]:
    """The angular frequency `2 tan(pi f dt) / dt` the trapezoidal memory update sees."""
    return 2.0 / dt * np.tan(np.pi * np.asarray(frequency, dtype=np.float64) * dt)


def zener(relaxation: Relaxation, dt: float) -> Zener:
    """Fit `relaxation` where the step sees it, its warped frequencies, so the discrete Q is the target.

    `M(omega) = M_U (1 - sum_l Y_l omega_l / (omega_l + i omega))`; `Q = Re M / Im M`
    is linear in the weights, solved in least squares on 8 frequencies per mechanism.
    Raises if a weight comes out negative, which no passive material has.
    """
    (low, high), nyquist = relaxation.band, 0.5 / dt
    if not (relaxation.quality > 0.0 and 0.0 < low < high < nyquist):
        raise ValueError(f"needs Q > 0 and 0 < low < high < {nyquist}: {relaxation}")
    if not 0.0 < relaxation.reference < nyquist or relaxation.mechanisms < 1:
        raise ValueError(f"needs 0 < reference < {nyquist}, a mechanism: {relaxation}")

    # the rates over the warped band, half their spacing past either end
    count = relaxation.mechanisms
    lo, hi = _warped([low, high], dt)
    pad = (hi / lo) ** (0.5 / (count - 1)) if count > 1 else 1.0
    rates = np.geomspace(lo / pad, hi * pad, count) if count > 1 else np.sqrt([lo * hi])

    # Re M / Q = Im M at 8 frequencies a mechanism, linear in the weights
    omega = _warped(np.geomspace(low, high, 8 * count), dt)[:, None]
    inverse = 1.0 / relaxation.quality
    system = (rates * omega + inverse * rates**2) / (rates**2 + omega**2)
    weights = np.linalg.lstsq(system, np.full(len(omega), inverse), rcond=None)[0]
    if not (weights >= 0.0).all():
        raise ValueError(f"the fit needs a negative weight, add mechanisms: {weights}")

    # the unrelaxed modulus that puts the phase speed at the reference
    reference = _warped(relaxation.reference, dt)
    modulus = 1.0 - np.sum(weights * rates / (rates + 1j * reference))
    return Zener(rates, weights, float(np.real(1.0 / np.sqrt(modulus)) ** 2))


def _band_free_origin(n: int, tile: int, core: int, halo: int, band: int) -> int | None:
    """The latest first core start, 1 or before, that puts no blocked tile's edge inside a wall's closure band."""
    for origin in range(1, 1 - core, -1):
        count = -(-(n - 1 - origin) // core)
        firsts = [origin + b * core - halo for b in range(1, count)]
        lasts = [first + tile - 1 for first in [origin - halo, *firsts][:-1]]
        if all(f <= 1 or f > band for f in firsts) and all(
            e >= n - 2 or e < n - 2 - band for e in lasts
        ):
            return origin
    return None


# ------------------------------- discretization setup --------------------------------
@dataclass
class ElasticWave(Simulation):
    """Staggered isotropic elasticity, parametrized by a density-scaling indicator gamma.

    Both wave speeds are held fixed and gamma scales the density, so
    `C = gamma * rho0 * C` scales inertia and stiffness alike and the stable timestep
    does not move with the design. This is the parametrization ultrasonic full waveform
    inversion reaches for, since a void is a density contrast at unchanged speeds.
    """

    density: float = None  # background density rho0
    wavespeed_p: float = None  # pressure wave speed
    wavespeed_s: float = None  # shear wave speed
    plane: str = "strain"  # "strain" or "stress", 2D only
    relaxation: Relaxation | None = None  # the material's own attenuation, None lossless
    attenuation: cpt.NDArray | None = None  # nodal scale on it: Q / attenuation, None 1

    kernel_path = KERNEL_PATH
    sensitivity_path = SENSITIVITY_PATH
    default_boundary = Traction
    gradient_names = ("mass", "stiff")
    accepts_pml = True
    pml_shifted = True
    pml_walls = (Clamped,)  # a traction wall behind the layer holds a growing surface wave
    fuses_adjoint = True  # the adjoint pair accumulates both gradients

    @property
    def ncomp(self) -> int:
        """One displacement component per axis."""
        return self.ndim

    @property
    def component_offsets(self) -> npt.NDArray[np.float64]:
        """Component `c` sits half a node up axis `c`: the staggering itself."""
        return 0.5 * np.eye(self.ndim)

    @property
    def nvoigt(self) -> int:
        """Stress components: `ndim` normal ones plus one per axis pair."""
        return len(PAIRS[self.ndim])

    @property
    def npairs(self) -> int:
        """Shear components, one per axis pair."""
        return self.nvoigt - self.ndim

    def __post_init__(self) -> None:
        """Validate the material, the 2D plane assumption and the faces, then derive the grid and the relaxation."""
        self.zener = None
        super().__post_init__()

        # the material, the plane and the faces
        if None in (self.density, self.wavespeed_p, self.wavespeed_s):
            raise ValueError("ElasticWave requires density, wavespeed_p, wavespeed_s")
        if self.plane not in ("strain", "stress"):
            raise ValueError(f"plane must be strain or stress: {self.plane}")
        if self.ndim == 3 and self.plane != "strain":
            raise ValueError("plane stress is a 2D reduction, not a 3D one")
        if self.wavespeed_s >= self.wavespeed_p:
            raise ValueError(
                f"wavespeed_s must be below wavespeed_p: "
                f"{self.wavespeed_s} >= {self.wavespeed_p}"
            )
        for pair in self.boundary:
            for condition in pair:
                if condition not in (Traction, Clamped):
                    raise ValueError(f"elastic faces are Traction or Clamped: {pair}")

        # the order the walls close at, and room for both closures
        if self.space_order not in CLOSURES:
            raise ValueError(f"the walls close up to order 8: {self.space_order}")
        least = 2 * closure_band(self.space_order, self.stencil) + 3
        if min(self.Nx) < least:
            raise ValueError(
                f"Nx {self.Nx} at order {self.space_order} needs {least} nodes an "
                f"axis for both closures"
            )

        # the relaxation, fitted to the step's dt, and the scale it takes per node
        if self.relaxation is not None:
            if self.pml is not None:
                raise ValueError("a relaxation takes no pml: line the faces with a sponge")
            self.zener = zener(self.relaxation, self.dt)
        if self.attenuation is not None:
            if self.relaxation is None:
                raise ValueError("an attenuation scales a relaxation: set one")
            if tuple(self.attenuation.shape) != tuple(self.Nx_padded):
                raise ValueError(
                    f"attenuation is {self.attenuation.shape}, not the padded grid "
                    f"{self.Nx_padded}"
                )
            # a negative scale is a gain, and a NaN fails the comparison too
            if not bool(cp.all(self.attenuation >= 0.0)):
                raise ValueError("attenuation must be non-negative everywhere")

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """The base flags, plus `-DUSE_PML` folding the layer into both step kernels, `-DRELAXATION` the memory and `-DATTENUATION` its scale."""
        flags = super().compile_flags + (("-DUSE_PML",) if self.pml is not None else ())
        if self.relaxation is not None:
            flags += (f"-DRELAXATION={self.relaxation.mechanisms}",)
        return flags + (("-DATTENUATION",) if self.attenuation is not None else ())

    @property
    def radius(self) -> int:
        """Half the stencil width, so `space_order` is twice it."""
        return self.space_order // 2

    @property
    def reach(self) -> int:
        """The strain reach compounds with the divergence one: `2 radius - 1` nodes."""
        return 2 * self.radius - 1

    @property
    def pml_margin(self) -> int:
        """Undamped layer nodes before the front: a stress the step corrects is read this far."""
        return self.radius - 1

    @property
    def lame(self) -> float:
        """First Lame parameter `rho0 * (c_p**2 - 2 c_s**2)`, reduced under plane stress, unrelaxed."""
        lam = self.density * (self.wavespeed_p**2 - 2.0 * self.wavespeed_s**2)
        lam *= self.unrelaxed
        if self.plane == "stress":
            return 2.0 * lam * self.shear / (lam + 2.0 * self.shear)
        return lam

    @property
    def shear(self) -> float:
        """Second Lame parameter `rho0 * c_s**2`, unrelaxed."""
        return self.density * self.wavespeed_s**2 * self.unrelaxed

    @property
    def unrelaxed(self) -> float:
        """The factor taking the moduli at the reference frequency to the unrelaxed ones the step reads, 1 lossless."""
        return 1.0 if self.zener is None else self.zener.unrelaxed

    def inverse_inertia(self, indicator: cpt.NDArray) -> cpt.NDArray:
        """Nodal `1 / (gamma rho0)`, the inertia the update damps by and a sponge scales its damping by."""
        mass = indicator * self.density
        return 1.0 / cp.maximum(mass, cp.finfo(self.dtype).tiny)

    def point_weights(self, half: tuple[int, ...]) -> cpt.NDArray:
        """The norm W of the points on the half grid of the axes `half` and on the nodes of the rest."""
        w = cp.ones(self.Nx_padded, dtype=self.dtype)
        for d, line in enumerate(self._norm_lines(half)):
            shape = [1] * self.ndim
            shape[d] = -1
            w *= cp.asarray(line.reshape(shape), dtype=self.dtype)
        return w

    def _norm_lines(self, half: tuple[int, ...]) -> list[npt.NDArray[np.float64]]:
        """Per axis the closure norms along its padded extent, 1 on the ghosts and past the walls."""
        lines = []
        for d, n in enumerate(self.Nx):
            node, half_points = closure_norms(self.space_order, int(n) - 3)
            line = np.ones(self.Nx_padded[d])
            if d in half:
                line[1 : n - 2] = half_points
            else:
                line[1 : n - 1] = node
            lines.append(line)
        return lines

    def build_materials(self, indicator: cpt.NDArray) -> dict:
        """The design field alone: the kernels average it onto the stress and component points."""
        mat = {"gamma": cp.ascontiguousarray(indicator, dtype=self.dtype)}
        if self.damping is not None:
            mat["damping"] = self.damping
        if self.attenuation is not None:
            mat["attenuation"] = cp.ascontiguousarray(
                self.attenuation, dtype=self.dtype
            )
        return mat

    def point_inverse_inertia(
        self, gamma: cpt.NDArray, lin_index: cpt.NDArray[cp.int32]
    ) -> cpt.NDArray:
        """`1 / (rho0 W mean gamma)` on the component points `lin_index`, the inverse mass a point load divides by.

        The kernels' `point_minv` leaves the norm W out, which the summation by parts
        cancels against the stresses' (`_point_norms`), so it is this times W.
        """
        component, node = lin_index // self.comp_stride, lin_index % self.comp_stride
        rows = [node // s % n for s, n in zip(self.strides, self.Nx_padded)]
        step = cp.asarray(self.strides, dtype=lin_index.dtype)[component]
        flat = gamma.ravel()
        mean = 0.5 * (flat[node] + flat[node + step])
        mass = self.density * self._point_norms(lin_index) * mean
        minv = 1.0 / cp.maximum(mass, cp.finfo(self.dtype).tiny)
        for face in faces_with(self, Clamped):
            d = face // 2
            wall = 1 if face % 2 == 0 else self.Nx[d] - 2
            minv = cp.where((rows[d] == wall) & (component != d), 0.0, minv)
        return minv.astype(self.dtype)

    def _point_norms(self, lin_index: cpt.NDArray[cp.int32]) -> cpt.NDArray:
        """The norm W on the component points `lin_index`: the half points' along its own axis."""
        component, node = np.divmod(cp.asnumpy(lin_index), self.comp_stride)
        nodal = self._norm_lines(())
        half = self._norm_lines(tuple(range(self.ndim)))
        weight = np.ones(len(node))
        for d in range(self.ndim):
            a = node // self.strides[d] % self.Nx_padded[d]
            weight *= np.where(component == d, half[d][a], nodal[d][a])
        return cp.asarray(weight, dtype=self.dtype)

    def define_step(self, kernels: cp.RawModule, mat: dict) -> Callable:
        """Closure launching the stress kernel and then the update over (u0, u1, u2)."""
        return self._define_pair(kernels, mat, adjoint=False)

    def define_adjoint_step(
        self, kernels: cp.RawModule, sens_kernels: cp.RawModule, mat: dict
    ) -> Callable:
        """Closure stepping the adjoint: the step itself, a relaxation's memory its own transpose, unless a pml breaks its symmetry."""
        return self._define_pair(kernels, mat, adjoint=self.pml is not None)

    def _define_pair(self, kernels: cp.RawModule, mat: dict, adjoint: bool) -> Callable:
        """The stress and update launches, a pml folded into both; fused past L2 without one."""
        if self._fuses_pair():
            return self._define_fused(mat)

        # the pair, a pml folded into both
        grid, block = grid_block(self)
        stress_kernel = kernels.get_function("stress_kernel")
        fd_kernel = kernels.get_function("fd_kernel")
        _, sargs, uargs = self.step_args(mat)
        memory = []
        if self.pml is not None:
            fold, memory = self._pml_fold(adjoint)
            sargs += fold
            uargs += fold

        # the relaxation's memory, coefficients and scale, after the pml it never meets
        if self.relaxation is not None:
            memory = [self._relaxation_memory()]
            sargs += [memory[0], self._relaxation_coefficients()]
            sargs += [mat["attenuation"]] if self.attenuation is not None else []

        def fd_step(u0, u1, u2):
            sargs[0] = u1
            stress_kernel(grid, block, sargs)
            uargs[0], uargs[1], uargs[2] = u0, u1, u2
            fd_kernel(grid, block, uargs)
            if adjoint:  # the strain memory swaps its two row blocks
                sargs[-1] = uargs[-1] = np.int32(3 - sargs[-1])
            return u2

        fd_step.memory = memory
        return fd_step

    def _fuses_pair(self) -> bool:
        """Whether one launch steps the pair: DRAM bounds it and the ring at most doubles the stresses."""
        if not ON_GPU:
            return False  # the fused tile shares memory
        device = cp.cuda.Device().attributes
        nodes = math.prod(map(int, self.Nx))  # a caller may pass numpy int32
        fields = (3 * self.ndim + self.nvoigt + 1) * nodes * self.dtype().itemsize
        tile = FUSED_TILE[self.ndim - 2] if self.ndim >= 2 else ()
        ring = math.prod(t + self.space_order for t in tile)
        return (
            self.ndim >= 2
            and min(tile) > closure_reach(self.space_order, self.stencil)
            and self.pml is None
            and self.relaxation is None
            and fields > device["L2CacheSize"]
            and ring <= 2 * math.prod(tile)
            and self._fused_shared() <= device["MaxSharedMemoryPerBlockOptin"]
        )

    def _define_fused(self, mat: dict) -> Callable:
        """The step as one launch, each block's stresses in shared memory, ring included."""
        args, launch = self._fused_launch(mat, ())

        def fd_step(u0, u1, u2):
            args[0], args[1], args[2] = u0, u1, u2
            launch()
            return u2

        fd_step.memory = []
        return fd_step

    def _fused_launch(self, mat: dict, flags: tuple[str, ...]) -> tuple[list, Callable]:
        """The fused step's argument list, compiled with `flags` too, and a launch over it."""
        tile = FUSED_TILE[self.ndim - 2]
        flags += tuple(f"-DTILE{d}={t}" for d, t in enumerate(tile))
        kernel = compile_kernels(self, flags=flags).get_function("fused_kernel")
        grid = tuple(-(-n // t) for n, t in zip(self.Nx_padded, tile))[::-1]
        shared = self._fused_shared()
        kernel.max_dynamic_shared_size_bytes = shared
        args = [None, None, None, *self.stress_material(mat)]
        args += [self.dtype(self.density), *self.damping_args(mat)]
        args += [face_mask(self, Clamped), np.int32(self.comp_stride)]
        args += [self.dtype(1.0 / d) for d in self.dx]
        args += axis_geometry(self, self.step_factors())

        def launch():
            kernel(grid, tile[::-1], args, shared_mem=shared)

        return args, launch

    def define_adjoint_gradient(
        self, kernels: cp.RawModule, mat: dict, grads: dict
    ) -> Callable:
        """Closure stepping the adjoint `l0` over `l1` in place, adding both gradients of `l1` against `u1`.

        The step kernels under `-DGRADIENT`, the inertia term summed by parts in time as
        `PressureWave` sums it; `kernels` goes unused.
        """
        mf = self.dtype(self.adjoint_mass_factor())
        if self._fuses_pair():
            args, launch = self._fused_launch(mat, ("-DGRADIENT",))
            args += [*self._density_args(grads), None, mf]
            at = len(args) - 2
            args += self.damping_gradient_args(grads)

            def fused_gradient_step(l0, l1, u1):
                args[0], args[1], args[2], args[at] = l0, l1, l0, u1
                launch()
                return l0

            fused_gradient_step.memory = []
            return fused_gradient_step

        # the pair, a pml folded into both
        gradient_kernels = compile_kernels(self, flags=("-DGRADIENT",))
        stress_kernel = gradient_kernels.get_function("stress_kernel")
        fd_kernel = gradient_kernels.get_function("fd_kernel")
        grid, block = grid_block(self)

        # the accumulators and the forward field, ahead of the pml arguments
        _, sargs, uargs = self.step_args(mat)
        sargs += [*self._density_args(grads)[1:], None]
        uargs += [grads["mass"], None, mf]
        at = len(sargs) - 1, len(uargs) - 2
        uargs += self.damping_gradient_args(grads)
        memory = []
        if self.pml is not None:
            fold, memory = self._pml_fold(True)
            sargs += fold
            uargs += fold

        # the relaxation's arguments, and the accumulators of its scale's density
        if self.relaxation is not None:
            memory = [self._relaxation_memory()]
            sargs += [memory[0], self._relaxation_coefficients()]
            sargs += [mat["attenuation"]] if self.attenuation is not None else []
            if "attenuation" in self.gradients:
                sargs += [grads[k] for k in ("a_normal", "a_shear") if k in grads]

        def adjoint_gradient_step(l0, l1, u1):
            sargs[0], sargs[at[0]] = l1, u1
            stress_kernel(grid, block, sargs)
            uargs[0], uargs[1], uargs[2], uargs[at[1]] = l0, l1, l0, u1
            fd_kernel(grid, block, uargs)
            if self.pml is not None:  # the strain memory swaps its two row blocks
                sargs[-1] = uargs[-1] = np.int32(3 - sargs[-1])
            return l0

        adjoint_gradient_step.memory = memory
        return adjoint_gradient_step

    def define_blocked_step(
        self, mat: dict, source: Source, sensors: cpt.NDArray[cp.int32] | None
    ) -> Blocked | None:
        """The 2D step advancing several steps a launch, excitation and record included, else None.

        Each thread block loads a tile of both components with a halo of as many strain
        and divergence reaches as it takes steps, forms the stresses and steps the tile
        in shared memory and writes back its core: bitwise the pair, the excitation and
        the record launched one by one. Taken where launches bound the pair (the
        candidate of `BLOCKED` with the fewest waves of tiles, while those stay within
        `BLOCKED_WAVES`) and past them at order 2 (`LARGE_BLOCKED`: fields past 2.25
        times L2, and inside L2 from `LARGE_SMS` multiprocessors); else None, as in 1D and 3D, in float64, above order 4, with a pml, a halo
        under 2 nodes, a source on a point the step holds, a sensor off the interior,
        or two sources or sensors on one point.
        """
        radius = self.radius
        if (
            not ON_GPU
            or self.ndim != 2
            or self.precision != "float32"
            or radius > len(BLOCKED)
            or self.pml is not None
            or self.relaxation is not None
            or min(self.Nx) < 4
        ):
            return None

        # launches bound a grid of few waves of tiles, DRAM one whose fields pass L2
        device = cp.cuda.Device().attributes
        sms = device["MultiProcessorCount"]
        reach = 2 * radius - 1
        waves = [
            -(-math.prod(tile_counts(self.Nx, b[0], b[2] * reach)) // sms)
            for b in BLOCKED[radius - 1]
        ]
        fields = (3 * self.ndim + self.nvoigt + 1) * math.prod(map(int, self.Nx)) * 4

        # the candidate, then a core and a halo as wide as its steps reach
        if min(waves) <= BLOCKED_WAVES[radius - 1]:
            block = BLOCKED[radius - 1][waves.index(min(waves))]
        elif fields > 2.25 * device["L2CacheSize"] or (
            fields <= device["L2CacheSize"] and sms >= LARGE_SMS
        ):
            block = LARGE_BLOCKED[radius - 1]
        else:
            block = None
        if block is None or block[2] * reach < 2:
            return None  # a halo under 2 leaves a ghost's mirror outside its tile
        tile, rows, steps = block
        halo = steps * reach
        core = [t - 2 * halo for t in tile]

        # the first cores moved until no tile edge cuts a wall's closure band
        band = closure_band(self.space_order, self.stencil)
        origin = [
            _band_free_origin(*axis, halo, band) for axis in zip(self.Nx, tile, core)
        ]
        if None in origin:
            return None
        cores = tile_counts(self.Nx, tile, halo, origin=origin)

        # sources on points the step moves, sensors in the interior, none twice
        sources = flatten_indices(self, source.position)
        targets = flatten_indices(self, sensors) if sensors is not None else sources[:0]
        upper = np.asarray(self.Nx)[:, None] - 2
        points, layers = [], []
        for index in (sources, targets):
            flat = cp.asnumpy(index)
            layer, node = np.divmod(flat, self.comp_stride)
            point = np.stack(np.divmod(node, self.Nx_padded[1]))
            # in the interior, each point once, the index fitting an entry's half
            if not ((point >= 1) & (point <= upper)).all():
                return None
            if len(flat) >= 2**16 or len(np.unique(flat)) != len(flat):
                return None
            points.append(point)
            layers.append(layer)

        # a source on its own axis' staggered ghost, which the update holds
        held = points[0][layers[0], np.arange(len(layers[0]))] > upper[layers[0], 0] - 1
        if held.any():
            return None

        # a tile's sources wherever its nodes reach, its sensors where its core does
        hits = [
            covering_hits(points[0], tile, core, halo, cores, origin=origin),
            owner_hits(points[1], points[1], core, origin=origin),
        ]
        lists = []
        for hit, layer in zip(hits, layers):
            lists += tile_lists(hit, tile, core, halo, cores, layer, origin=origin)

        # the kernel and its arguments, the pointers swapped per launch
        flags = (f"-DSTEPS={steps}", f"-DTILE0={tile[0]}", f"-DTILE1={tile[1]}")
        kernels = compile_kernels(self, flags=(*flags, f"-DROWS={rows}"))
        kernel = kernels.get_function("blocked_kernel")
        # both components, three stresses and the design, each in a guard ring
        shared = 6 * (tile[0] + 2 * radius) * (tile[1] + 2 * radius) * 4
        if shared > device["MaxSharedMemoryPerBlockOptin"]:
            return None
        kernel.max_dynamic_shared_size_bytes = shared

        # the arguments, the pointers and the per-call values filled in per launch
        weights = self.excitation_weights(mat, sources)
        args = [None, None, None, None, *self.stress_material(mat)]
        args += [self.dtype(self.density), *self.damping_args(mat), None, weights]
        args += [np.int32(len(sources)), None, np.int32(len(targets)), *lists, None]
        slots = LaunchSlots(len(args) - 10, len(args) - 7, len(args) - 1, None)
        args += [face_mask(self, Clamped), np.int32(self.comp_stride)]
        args += [self.dtype(1.0 / d) for d in self.dx]
        args += [*axis_geometry(self, self.step_factors()), *map(np.int32, origin)]
        launches = [(kernel, tuple(cores[::-1]), None)]
        return blocked_launches(steps, launches, (tile[1], rows), shared, args, slots)

    def _fused_shared(self) -> int:
        """Bytes of the fused step's stresses: its tile and a ring a radius wide."""
        ring = math.prod(t + self.space_order for t in FUSED_TILE[self.ndim - 2])
        return self.nvoigt * ring * self.dtype().itemsize

    def _pml_fold(self, adjoint: bool) -> tuple[list, list]:
        """The step kernels' pml arguments and the memory per lined axis."""
        slabs = {d: rest for d, *rest in self.pml_slabs()}
        unlined = cp.zeros(1, dtype=self.dtype)
        fold, memory = [], []
        for d in range(self.ndim):
            if d not in slabs:
                fold += [unlined, unlined, np.int32(0), np.int32(0)]
                continue
            lo, hi, profile, plane = slabs[d]
            # the strain then the divergence memory per component, the adjoint's
            # strain memory twice: read off one block and settled into the other
            rows = (3 if adjoint else 2) * self.ndim
            aux = cp.zeros((rows, (lo + hi) * plane), dtype=self.dtype)
            memory.append(aux)
            fold += [aux, profile, np.int32(lo), np.int32(hi)]
        return fold + [np.int32(1 if adjoint else 0)], memory

    def step_args(self, mat: dict) -> tuple[cpt.NDArray, list, list]:
        """A stress scratch and the argument lists of the stress and update kernels on it."""
        # the stress scratch outlives the closure, its ghost region never written
        sigma = cp.zeros((self.nvoigt, *self.Nx_padded), dtype=self.dtype)
        clamped = face_mask(self, Clamped)
        inv_dx = [self.dtype(1.0 / d) for d in self.dx]
        sargs = [None, sigma, *self.stress_material(mat), clamped]
        sargs += [np.int32(self.comp_stride), *axis_geometry(self, inv_dx)]
        uargs = [None, None, None, sigma, mat["gamma"], self.dtype(self.density)]
        uargs += [*self.damping_args(mat), clamped, np.int32(self.comp_stride)]
        uargs += axis_geometry(self, self.step_factors())
        return sigma, sargs, uargs

    def _require_unrelaxed(self) -> None:
        """Raise under a relaxation: only the adjoint pair of `sensitivity` carries its memory."""
        if self.relaxation is not None:
            raise NotImplementedError(
                "a relaxation's memory cannot be reversed, rebuilt or left out of the "
                "gradient; use sensitivity or source_sensitivity"
            )

    def _relaxation_memory(self) -> cpt.NDArray:
        """The memory variables, `mechanisms` rows per Voigt row, each a padded grid."""
        rows = self.relaxation.mechanisms * self.nvoigt
        return cp.zeros((rows, *self.Nx_padded), dtype=self.dtype)

    def _relaxation_coefficients(self) -> cpt.NDArray:
        """`c0` then `(a, read, drive)` per mechanism, the trapezoidal update centred on the step; under an attenuation `1 - c0`, the unit body's correction."""
        rates, weights, _ = self.zener
        half = 0.5 * rates * self.dt
        a = (1.0 - half) / (1.0 + half)
        b = 2.0 * half * weights / (1.0 + half)
        rows = np.stack([a, 0.5 * (1.0 + a), b], axis=1).ravel()
        first = 0.5 * b.sum() if self.attenuation is not None else 1.0 - 0.5 * b.sum()
        return cp.asarray([first, *rows], dtype=self.dtype)

    def damping_args(self, mat: dict) -> list:
        """The damping field and the step it is scaled by, if there is one."""
        if self.damping is None:
            return []
        return [mat["damping"], self.dtype(self.dt)]

    def stress_material(self, mat: dict) -> list:
        """The design field and the two Lame parameters, as the kernels take them."""
        return [mat["gamma"], self.dtype(self.lame), self.dtype(self.shear)]

    def excitation_weights(
        self, mat: dict, lin_index: cpt.NDArray[cp.int32]
    ) -> cpt.NDArray:
        """Source weights `dt**2 / (inertia V)`: the kernel inertia, and so its `beta`, leaves the volume out."""
        volume = self.dtype(1.0 / float(np.prod(self.dx)))
        minv = self.point_inverse_inertia(mat["gamma"], lin_index)
        weight = minv * volume
        if self.damping is not None:
            # the kernel's beta, whose inertia leaves the norm out
            node = lin_index % np.int32(self.comp_stride)
            beta = 0.5 * minv * self._point_norms(lin_index)
            weight = weight / (1.0 + beta * mat["damping"].ravel()[node] * self.dt)
        return (self.dtype(self.dt**2 * self.source_factor()) * weight).astype(
            self.dtype
        )

    def parametrization_jacobian(self, indicator: cpt.NDArray) -> tuple:
        """Gamma scales inertia and stiffness alike, so both derivatives are 1."""
        return 1.0, 1.0

    def step_factors(self) -> list:
        """Per-axis update factors `dt**2 / dx`, the strain carrying the other `1 / dx`."""
        return [self.dtype(self.dt**2 / d) for d in self.dx]

    def source_factor(self) -> float:
        """Source scaling, unscaled since rho0 is already folded into the point inertia."""
        return 1.0

    def adjoint_weights(self, sensors: cpt.NDArray[cp.int32]) -> cpt.NDArray:
        """`1 / V`: dJ/du is nodal, so it undoes the volume the source weights divide by."""
        volume = self.dtype(1.0 / float(np.prod(self.dx)))
        return cp.full(sensors.shape[1], volume, dtype=self.dtype)

    def gradient_fields(self, mat: dict) -> dict[str, cpt.NDArray]:
        """Accumulators on the component and stress points, plus the design they chain to."""
        grads = {
            "mass": cp.zeros((self.ncomp, *self.Nx_padded), dtype=self.dtype),
            "normal": cp.zeros(self.Nx_padded, dtype=self.dtype),
        }
        if self.ndim > 1:
            grads["shear"] = cp.zeros((self.npairs, *self.Nx_padded), dtype=self.dtype)
        if "damping" in self.gradients:
            grads["damping"] = cp.zeros_like(grads["mass"])
        if "attenuation" in self.gradients:
            grads["a_normal"] = cp.zeros_like(grads["normal"])
            if self.ndim > 1:
                grads["a_shear"] = cp.zeros_like(grads["shear"])
        # the point averages have a design dependent chain rule, so keep the field
        grads["design"] = mat["gamma"]
        return grads

    def finalize_gradients(self, grads: dict, kernels: cp.RawModule) -> dict:
        """Chain the point densities through the averages onto the nodal design field."""
        gamma = grads["design"]
        g_mass = cp.zeros(self.Nx_padded, dtype=self.dtype)
        for c in range(self.ncomp):
            density = grads["mass"][c] * self.point_weights((c,)) * self.density
            g_mass += point_average_adjoint(self, density, c)
        # the normal density sits on the nodes, so its chain rule is the weight alone
        g_stiff = grads["normal"] * self.point_weights(())
        for p, axes in enumerate(PAIRS[self.ndim][self.ndim :]):
            density = grads["shear"][p] * self.point_weights(axes)
            g_stiff += pair_average_adjoint(self, density, gamma, axes)
        out = {"mass": g_mass, "stiff": g_stiff}
        if "damping" in grads:
            # each component point reads the damping of its storage node
            out["damping"] = sum(
                grads["damping"][c] * self.point_weights((c,))
                for c in range(self.ncomp)
            )
        if "a_normal" in grads:
            # every stress point reads the scale of its storage node, times its gamma
            out["attenuation"] = grads["a_normal"] * gamma * self.point_weights(())
            for p, axes in enumerate(PAIRS[self.ndim][self.ndim :]):
                weight = pair_average(self, gamma, axes) * self.point_weights(axes)
                out["attenuation"] += grads["a_shear"][p] * weight
        return out

    def _density_args(self, grads: dict) -> list:
        """The accumulator and material head shared by the gradient and Frechet closures."""
        args = [grads["mass"], grads["normal"]]
        if self.ndim > 1:
            args.append(grads["shear"])
        return args

    def define_gradient(
        self, kernels: cp.RawModule, mat: dict, grads: dict
    ) -> Callable:
        """Closure accumulating the point mass and stress-point stiffness densities."""
        self._require_unrelaxed()
        gradient_kernel = kernels.get_function("gradient_kernel")
        grid, block = grid_block(self)
        inv_dx = [self.dtype(1.0 / d) for d in self.dx]
        args = (
            self._density_args(grads)
            + [None, None, None, None]
            + [
                self.dtype(self.lame),
                self.dtype(self.shear),
                self.dtype(1.0 / self.dt**2),
                *self.damping_gradient_args(grads),
                face_mask(self, Clamped),
                np.int32(self.comp_stride),
                *axis_geometry(self, inv_dx),
            ]
        )
        head = len(self._density_args(grads))

        def gradient_step(u0, u1, u2, l1):
            args[head], args[head + 1] = u0, u1
            args[head + 2], args[head + 3] = u2, l1
            gradient_kernel(grid, block, args)

        return gradient_step

    def define_frechet(
        self, kernels: cp.RawModule, accs: dict, sign: float
    ) -> Callable:
        """Closure accumulating both quadratic densities of one field triplet, times `sign`."""
        self._require_unrelaxed()
        frechet_kernel = kernels.get_function("frechet_kernel")
        grid, block = grid_block(self)
        inv_dx = [self.dtype(1.0 / d) for d in self.dx]
        args = (
            self._density_args(accs)
            + [None, None, None]
            + [
                self.dtype(self.lame),
                self.dtype(self.shear),
                self.dtype(sign / (2.0 * self.dt) ** 2),
                self.dtype(-sign),
                face_mask(self, Clamped),
                np.int32(self.comp_stride),
                *axis_geometry(self, inv_dx),
            ]
        )
        head = len(self._density_args(accs))

        def frechet_step(u0, u1, u2):
            args[head], args[head + 1], args[head + 2] = u0, u1, u2
            frechet_kernel(grid, block, args)

        return frechet_step
