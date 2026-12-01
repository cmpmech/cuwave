"""The grid, the compile-time configuration, and the time loop every equation shares.

`Simulation` holds both and leaves the physics to a subclass in its own module
(`scalar.py`, `elastic.py`, `anisotropic.py`, `maxwell.py`), which names its kernel
sources and supplies the material and factor hooks. The `define_*` factories bind
compiled kernels to one such configuration, and `simulate` loops over the closures they
return.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from .backend import ON_GPU, cp, cpt
from .boundary import (
    Pml,
    canonical_boundary,
    define_boundary,
    pml_profiles,
    pml_widths,
    validate_pml,
)
from .decomposition import EVERY, active, decomposable, exchange
from .stencils import STENCILS, cell_coefficients, preamble

PML_THREADS = 256  # threads per block of a pml slab launch
GRADIENTS = ("damping", "attenuation")  # the fields `Simulation.gradients` may name

# Voigt row order per dimension as (k, l) strain pairs; the shear rows are PAIRS[d][d:]
PAIRS = {
    1: ((0, 0),),
    2: ((0, 0), (1, 1), (0, 1)),
    3: ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)),
}


# ------------------------------------- utilities -------------------------------------
def stable_dt(
    dx: tuple[float, ...],
    wavespeed: float,
    space_order: int = 2,
    stencil: str = "optimized",
) -> float:
    """CFL-stable timestep for an explicit scheme with grid spacing `dx`."""
    # the flux symbol peaks on the grid's Nyquist mode, at the alternating sum
    c = cell_coefficients(space_order // 2, stencil)
    lam = 4.0 * abs(float(c @ (-1.0) ** np.arange(len(c))))
    return 2.0 / (wavespeed * float(np.sqrt(lam * sum(1.0 / d**2 for d in dx))))


def stable_timestep(
    sim: Simulation,
    indicator: cpt.NDArray,
    iterations: int = 60,
    safety: float = 0.95,
) -> float:
    """Largest stable timestep for `sim` under `indicator`, measured not estimated.

    The leapfrog is stable while the spectral radius of `dt**2 minv L` stays under 4,
    and `L` is symmetric with `minv` diagonal, so a power iteration on the step kernel
    itself converges to that radius. Exact for any order, any material and any boundary
    layout, where `stable_dt` only knows the wave speed and the spacing.

    Args:
        sim: the simulation to measure, whose own `dt` sets the scale of the answer.
        indicator: the design field, which is what a high contrast enters through.
        iterations: power iterations, 60 being ample for three digits.
        safety: fraction of the bound to return.

    Returns:
        the timestep to build `sim` with. A wide stencil over a strong contrast can put
        this far below `stable_dt`, which is the signal to drop `space_order` rather
        than to shrink `dt`.
    """
    # the interior operator alone: a pml's memory would make the iteration nonlinear
    sim = replace(sim, pml=None)
    mat = sim.build_materials(indicator)
    step = sim.define_step(compile_kernels(sim), mat)
    shifts = sim.component_offsets
    if shifts is None:
        shifts = np.zeros((sim.ncomp, sim.ndim))
    slices = [
        (c, *(slice(1, n - 1 - (shifts[c][d] > 0)) for d, n in enumerate(sim.Nx)))
        for c in range(sim.ncomp)
    ]
    field = cp.asarray(
        np.random.default_rng(0).standard_normal((sim.ncomp, *sim.Nx_padded)),
        dtype=sim.dtype,
    )
    zero = cp.zeros_like(field)
    out = cp.zeros_like(field)

    def masked(values):
        kept = cp.zeros_like(values)
        for sl in slices:
            kept[sl] = values[sl]
        return kept

    field = masked(field)
    value = 0.0
    for _ in range(iterations):
        field /= cp.linalg.norm(field)
        out[...] = 0.0
        step(zero, field, out)
        applied = masked(2.0 * field - out)
        value = float(cp.sum(field * applied))
        field = applied
    if value <= 0.0:
        raise ValueError(f"the operator came back non-positive: {value}")
    return safety * sim.dt * float(np.sqrt(4.0 / value))


# -------------------------------------- helpers --------------------------------------
def padded_shape(Nx: tuple[int, ...]) -> tuple[int, ...]:
    """Pad the fastest (last) axis of `Nx` up to a multiple of 32, for coalesced access."""
    return (*Nx[:-1], ((Nx[-1] + 31) // 32) * 32)


def mirror_ghosts(sim: Simulation, field: cpt.NDArray) -> cpt.NDArray:
    """Mirror `field`'s ghost layer onto its second-interior node, for homogeneous Neumann."""
    for d in range(sim.ndim):
        for ghost, mirror in ((0, 2), (sim.Nx[d] - 1, sim.Nx[d] - 3)):
            dst = [slice(None)] * sim.ndim
            dst[d] = ghost
            src = [slice(None)] * sim.ndim
            src[d] = mirror
            field[tuple(dst)] = field[tuple(src)]
    return field


def grid_coords(
    Nx: tuple[int, ...], dx: tuple[float, ...], dtype: npt.DTypeLike = cp.float64
) -> list[cpt.NDArray]:
    """Padded grid coordinates for shape `Nx` at spacing `dx`, with node 1 at the origin."""
    # indices 0 and -1 are ghost nodes outside the domain
    axes = [(cp.arange(n, dtype=dtype) - 1) * d for n, d in zip(padded_shape(Nx), dx)]
    return cp.meshgrid(*axes, indexing="ij")


class Blocked(NamedTuple):
    """A step closure advancing several steps a launch, `step(U, V, t, signal, record)`."""

    steps: int  # the steps one call advances, a divisor of CHUNK / 2
    step: Callable


def tile_counts(
    Nx: tuple[int, ...],
    tile: tuple[int, int],
    halo: int,
    *,
    origin: tuple[int, int] = (1, 1),
) -> list[int]:
    """Tiles per axis whose cores, `tile` less `halo` each side, cover the interior from `origin`."""
    return [-(-(n - 1 - o) // (t - 2 * halo)) for n, t, o in zip(Nx, tile, origin)]


class TileHits(NamedTuple):
    """The (tile, point) pairs a blocked step lists, over the two tiled axes."""

    tiles: npt.NDArray[np.int64]  # (2, hits) the tile per axis
    nodes: npt.NDArray[np.int64]  # (2, hits) the point's node per axis
    j: npt.NDArray[np.int64]  # (hits,) the point's column among the points


def covering_hits(
    points: npt.NDArray[np.int64],
    tile: tuple[int, int],
    core: list[int],
    halo: int,
    cores: list[int],
    *,
    origin: tuple[int, int] = (1, 1),
) -> TileHits:
    """Every tile whose nodes, halo included, take one of the (2, num) `points`.

    Args:
        points: (2, num) grid indices on the tiled axes.
        tile: nodes of a tile per axis, halo included.
        core: nodes of a tile's core per axis.
        halo: nodes each side between a tile's edge and its core.
        cores: tiles per axis.
        origin: the first core's first node per axis, 1 or before.
    """
    j = np.arange(points.shape[1])
    # tiles starting at origin + b C - halo hold rows up to tile - 1 past their start
    low = [(points[d] - origin[d] + halo - tile[d]) // core[d] + 1 for d in (0, 1)]
    high = [(points[d] - origin[d] + halo) // core[d] for d in (0, 1)]
    spans = [-(-tile[d] // core[d]) for d in (0, 1)]
    hits = []
    for o0, o1 in itertools.product(range(spans[0]), range(spans[1])):
        b = (low[0] + o0, low[1] + o1)
        ok = (b[0] <= high[0]) & (b[1] <= high[1]) & (b[0] >= 0) & (b[1] >= 0)
        ok &= (b[0] < cores[0]) & (b[1] < cores[1])
        hits.append((np.stack([b[0][ok], b[1][ok]]), points[:, ok], j[ok]))
    return TileHits(*(np.concatenate(h, axis=-1) for h in zip(*hits)))


def owner_hits(
    points: npt.NDArray[np.int64],
    owners: npt.NDArray[np.int64],
    core: list[int],
    *,
    origin: tuple[int, int] = (1, 1),
) -> TileHits:
    """The one tile whose core holds each of the (2, num) `owners` nodes, for `points`."""
    tiles = (owners - np.asarray(origin)[:, None]) // np.asarray(core)[:, None]
    return TileHits(tiles, points, np.arange(points.shape[1]))


def column_keys(
    hits: TileHits,
    tile: tuple[int, int],
    core: list[int],
    halo: int,
    cores: list[int],
    *,
    origin: tuple[int, int] = (1, 1),
) -> npt.NDArray[np.int64]:
    """Each hit's tile, row-major over `cores`, times the tile's nodes plus its node in it."""
    (b0, b1), (a0, a1) = hits.tiles, hits.nodes
    first = [o + b * c - halo for o, b, c in zip(origin, (b0, b1), core)]
    local = (a0 - first[0]) * tile[1] + a1 - first[1]
    return (b0 * cores[1] + b1) * (tile[0] * tile[1]) + local


def tile_lists(
    hits: TileHits,
    tile: tuple[int, int],
    core: list[int],
    halo: int,
    cores: list[int],
    layers: npt.NDArray[np.int64] | None = None,
    *,
    origin: tuple[int, int] = (1, 1),
) -> list[cpt.NDArray]:
    """The points each 2D blocked tile holds: CSR row starts, entries `local | j << 16`.

    Args:
        hits: the tiles holding each point.
        tile: nodes of a tile per axis, halo included.
        core: nodes of a tile's core per axis.
        halo: nodes each side between a tile's edge and its core.
        cores: tiles per axis.
        layers: (num,) a component per point, `local` counting the tile's nodes
            once per component before it, or None for one component.
        origin: the first core's first node per axis, 1 or before.
    """
    keys = column_keys(hits, tile, core, halo, cores, origin=origin)
    ids, local = np.divmod(keys, tile[0] * tile[1])
    if layers is not None:
        local = local + layers[hits.j] * (tile[0] * tile[1])
    order = np.argsort(ids, kind="stable")
    entries = (local | hits.j << 16)[order].astype(np.uint32)
    starts = np.searchsorted(ids[order], np.arange(cores[0] * cores[1] + 1))
    return [cp.asarray(starts, dtype=cp.int32), cp.asarray(entries)]


class Recorded(NamedTuple):
    """A step closure advancing several steps a launch into a history, `step(history, t, signal)`."""

    steps: int  # the steps one call advances, a divisor of CHUNK
    step: Callable


class LaunchSlots(NamedTuple):
    """The positions in a blocked kernel's argument list a call fills in."""

    signal: int  # the (N, num_sources) source record
    record: int  # the (N, num_sensors) sensor record, or a dummy
    step: int  # the first step the call advances
    blocks: int | None  # the list a kernel decodes its thread block from, if any


class TiledLaunch(NamedTuple):
    """A blocked kernel's launch before it is wrapped into a step, as `blocked_launches` takes it."""

    steps: int  # the steps one call advances
    launches: list  # (kernel, grid, blocks) each, as `blocked_launches` takes them
    block: tuple[int, ...]  # threads per block
    shared: int  # dynamic shared memory per block in bytes
    args: list  # the kernels' arguments, the fields and `slots` filled per call
    slots: LaunchSlots  # where in `args` a call puts what changes per call


def blocked_launches(
    steps: int,
    launches: list[tuple[cp.RawKernel, tuple[int, ...], cpt.NDArray | None]],
    block: tuple[int, ...],
    shared: int,
    args: list,
    slots: LaunchSlots,
) -> Blocked:
    """The launches of a blocked kernel, `step(U, V, t, signal, record)`.

    Args:
        steps: the steps one call advances.
        launches: (kernel, grid, blocks) each, `blocks` the list the kernel decodes
            its thread block from, or None; every kernel takes u0, u1, v0, v1 first.
        block: threads per block.
        shared: dynamic shared memory per block in bytes.
        args: the kernels' arguments, the fields and `slots` filled per call.
        slots: where in `args` the call puts what changes per call.
    """
    at_signal, at_record, at_t, at_blocks = slots
    dummy = cp.zeros(1, dtype=args[4].dtype)

    def blocked_step(U, V, t, signal, record=None):
        # U[t % 2] holds u^(t - 1) and U[1 - t % 2] u^t, as the plain rotation does
        args[0], args[1] = U[t % 2], U[1 - t % 2]
        args[2], args[3] = V[(t + steps) % 2], V[(t + steps - 1) % 2]
        args[at_signal] = signal
        args[at_record] = dummy if record is None else record
        args[at_t] = np.int32(t)
        for kernel, grid, blocks in launches:
            if blocks is not None:
                args[at_blocks] = blocks
            kernel(grid, block, args, shared_mem=shared)

    return Blocked(steps, blocked_step)


@dataclass
class Source:
    position: cpt.NDArray[cp.int32]  # (ndim, num_sources) grid indices
    signal: cpt.NDArray  # (N, num_sources) time series


# W is the cell volume a node owns; docs/sensitivity.md derives it
def apply_cell_weights(sim: Simulation, field: cpt.NDArray) -> cpt.NDArray:
    """In-place multiply of `field` by the cell weights W."""
    # axes in sequence, so a corner compounds to 1/4 (1/8 in 3D)
    for d in range(sim.ndim):
        for index in (1, sim.Nx[d] - 2):
            face = [slice(None)] * sim.ndim
            face[d] = index
            field[tuple(face)] *= 0.5
    return field


def sensor_cell_weights(sim: Simulation, sensors: cpt.NDArray[cp.int32]) -> cpt.NDArray:
    """Cell weights W at the sensor nodes only, as a (num_sensors,) vector."""
    # the nested loop of apply_cell_weights, so the two agree on a degenerate axis too
    w = cp.ones(sensors.shape[1], dtype=sim.dtype)
    for d in range(sim.ndim):
        for index in (1, sim.Nx[d] - 2):
            w = cp.where(grid_rows(sim, sensors)[d] == index, w * 0.5, w)
    return w


def grid_rows(
    sim: Simulation, position: cpt.NDArray[cp.int32]
) -> cpt.NDArray[cp.int32]:
    """The `ndim` spatial rows of `position`, dropping a leading component row."""
    return position[-sim.ndim :]


def flatten_indices(
    sim: Simulation, position: cpt.NDArray[cp.int32]
) -> cpt.NDArray[cp.int32]:
    """Collapse (node_rows, num) indices `position` into flat indices of the field.

    A vector unknown takes a leading component row, folded in as
    `component * comp_stride`, so the gather and scatter kernels stay scalar.
    """
    if position.shape[0] != sim.node_rows:
        raise ValueError(
            f"position needs {sim.node_rows} rows for ncomp={sim.ncomp} in "
            f"{sim.ndim}D, not {position.shape[0]}"
        )
    lin = cp.zeros(position.shape[1], dtype=cp.int32)
    for d in range(sim.ndim):
        lin += grid_rows(sim, position)[d] * cp.int32(sim.strides[d])
    if sim.ncomp > 1:
        lin += position[0] * cp.int32(sim.comp_stride)
    return lin


# --------------------------------- staggered lattice ---------------------------------
def wall_weights(sim: Simulation, axes: tuple[int, ...]) -> cpt.NDArray:
    """Cell weights of a point family staggered along `axes`: halved on the other walls."""
    w = cp.ones(sim.Nx_padded, dtype=sim.dtype)
    for d in set(range(sim.ndim)) - set(axes):
        for index in (1, sim.Nx[d] - 2):
            wall = [slice(None)] * sim.ndim
            wall[d] = index
            w[tuple(wall)] *= 0.5
    return w


def point_average(sim: Simulation, field: cpt.NDArray, c: int) -> cpt.NDArray:
    """Arithmetic mean of `field` over the two nodes component `c` sits between."""
    out = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    lo = tuple(slice(0, n - 1) if d == c else slice(0, n) for d, n in enumerate(sim.Nx))
    hi = tuple(slice(1, n) if d == c else slice(0, n) for d, n in enumerate(sim.Nx))
    out[lo] = 0.5 * (field[lo] + field[hi])
    return out


def point_average_adjoint(sim: Simulation, density: cpt.NDArray, c: int) -> cpt.NDArray:
    """Transpose of `point_average`: half of `density` back onto each node it spans."""
    out = 0.5 * density
    to = [slice(None)] * sim.ndim
    fro = [slice(None)] * sim.ndim
    to[c], fro[c] = slice(1, None), slice(0, -1)
    out[tuple(to)] += 0.5 * density[tuple(fro)]
    return out


def point_harmonic(sim: Simulation, field: cpt.NDArray, c: int) -> cpt.NDArray:
    """Harmonic mean of `field` over the two nodes component `c` sits between.

    The material a component crossing an interface sees in series, so it is second
    order where `point_average` is first (Farjadpour et al. 2006,
    https://doi.org/10.1364/OL.31.002972).
    """
    mean = point_average(sim, 1.0 / cp.maximum(field, cp.finfo(sim.dtype).tiny), c)
    return cp.where(mean > 0.0, 1.0 / cp.maximum(mean, cp.finfo(sim.dtype).tiny), 0.0)


def point_harmonic_adjoint(
    sim: Simulation, density: cpt.NDArray, field: cpt.NDArray, c: int
) -> cpt.NDArray:
    """Transpose of `point_harmonic`: d(harmonic mean)/d(node) is `(mean / node)**2 / 2`."""
    safe = cp.maximum(field, cp.finfo(sim.dtype).tiny)
    mean = point_harmonic(sim, field, c)
    return point_average_adjoint(sim, density * mean * mean, c) / (safe * safe)


def pair_average(
    sim: Simulation, field: cpt.NDArray, axes: tuple[int, int]
) -> cpt.NDArray:
    """Harmonic mean of `field` over the four nodes a pair point straddles.

    Harmonic for the reason the cell scheme uses it: it keeps the coefficient single
    valued across a material jump.
    """
    out = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    safe = cp.maximum(field, cp.finfo(sim.dtype).tiny)
    inner = tuple(
        slice(0, n - 1) if d in axes else slice(0, n) for d, n in enumerate(sim.Nx)
    )
    for bits in itertools.product((0, 1), repeat=2):
        shifted = tuple(
            slice(bits[axes.index(d)], n - 1 + bits[axes.index(d)])
            if d in axes
            else slice(0, n)
            for d, n in enumerate(sim.Nx)
        )
        out[inner] += 1.0 / safe[shifted]
    out[inner] = 4.0 / out[inner]
    return out


def pair_average_adjoint(
    sim: Simulation, density: cpt.NDArray, field: cpt.NDArray, axes: tuple[int, int]
) -> cpt.NDArray:
    """Transpose of `pair_average`: d(harmonic mean)/d(node) is `(mean / node)**2 / 4`."""
    safe = cp.maximum(field, cp.finfo(sim.dtype).tiny)
    mean = pair_average(sim, field, axes)
    scattered = density * mean * mean * 0.25
    out = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    for bits in itertools.product((0, 1), repeat=2):
        to = [slice(None)] * sim.ndim
        fro = [slice(None)] * sim.ndim
        for d, b in zip(axes, bits):
            to[d], fro[d] = slice(b, None), slice(0, -b if b else None)
        out[tuple(to)] += scattered[tuple(fro)] / safe[tuple(to)] ** 2
    return out


# -------------------------------- discretization setup -------------------------------
@dataclass
class Simulation:
    """Grid, timestepping, and compile-time configuration shared by all wave equations."""

    Nx: tuple[int, ...]  # logical grid points per axis (incl. ghost nodes)
    dx: tuple[float, ...]
    N: int  # number of time steps
    dt: float
    threads: tuple[int, ...]  # threads per block, per axis
    precision: str = "float32"  # "float32" or "float64"
    space_order: int = 2  # finite difference order: any even number
    stencil: str = "optimized"  # or "taylor": the full radius fitted for dispersion
    boundary: tuple = None  # ((low, high),) per axis; None is the equation's default
    damping: cpt.NDArray | None = None  # nodal field d, None for a lossless operator
    domain: cpt.NDArray | None = None  # nodal mask of the physical domain, None for all
    dirichlet: cpt.NDArray | None = None  # nodal mask held at zero, its cells left open
    pml: Pml | None = None  # perfectly matched layer behind the faces, None for none
    devices: tuple[int, ...] | None = None  # GPUs axis 0 is split over, None for one
    gradients: tuple[str, ...] = ()  # fields differentiated besides the material

    accepts_domain = False  # whether the step kernel honours -DUSE_DOMAIN
    accepts_pml = False  # whether the step and its adjoint carry the pml memory terms
    pml_shifted = False  # whether a pml needs the CFS shift, cross terms coupling it
    pml_walls = None  # the conditions a lined face may carry, None for any
    fuses_adjoint = False  # whether the gradients ride in the adjoint step kernels
    fuses_superposition = False  # whether the Frechet integrands ride in the step kernel

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """`-DUSE_DAMPING` and `-DUSE_DOMAIN` for the fields that are set, `-D<NAME>_GRADIENT` per name of `gradients`."""
        if self.masked and not self.accepts_domain:
            raise ValueError(f"{type(self).__name__} steps every node: unset domain")
        flags = ("-DUSE_DAMPING",) if self.damping is not None else ()
        flags += ("-DUSE_DOMAIN",) if self.masked else ()
        return flags + tuple(f"-D{name.upper()}_GRADIENT" for name in self.gradients)

    @property
    def masked(self) -> bool:
        """Whether `domain` or `dirichlet` takes nodes out of the stepped set."""
        return self.domain is not None or self.dirichlet is not None

    def define_folded_step(
        self, kernels: cp.RawModule, mat: dict, source: Source
    ) -> Callable | None:
        """The step, the excitation and the ghost refill in fewer launches, `step(u0, u1, u2, signal, t)`: None here."""
        return None

    def define_recorded_step(self, mat: dict, source: Source) -> Recorded | None:
        """The step advancing several steps a launch into a history, `step(history, t, signal)`: None here."""
        return None

    kernel_path = None  # forward source this equation compiles, set by the subclass
    sensitivity_path = None  # and the adjoint one
    default_boundary = None  # what `boundary=None` means for this equation

    @property
    def ncomp(self) -> int:
        """Field components per node: 1 for a scalar unknown, `ndim` for a vector one."""
        return 1

    @property
    def component_offsets(self) -> npt.NDArray[np.float64] | None:
        """(ncomp, ndim) grid offsets of each component in units of `dx`, or None for nodal."""
        return None

    @property
    def reach(self) -> int:
        """Nodes one step reads past a point, which a reconstruction strip must cover."""
        return self.space_order // 2

    @property
    def pml_margin(self) -> int:
        """Undamped layer nodes before the front, where the step reads what a pml corrects."""
        return 0

    def __post_init__(self) -> None:
        """Derive `ndim`, padded shape, strides, dtype, and canonical `boundary`."""
        self.ndim = len(self.Nx)
        self.Nx_padded = padded_shape(self.Nx)
        # C-contiguous strides over the padded shape (last axis has unit stride)
        strides = [1] * self.ndim
        for d in range(self.ndim - 2, -1, -1):
            strides[d] = strides[d + 1] * self.Nx_padded[d + 1]
        self.strides = tuple(strides)
        self.dtype = cp.float32 if self.precision == "float32" else cp.float64
        self.boundary = canonical_boundary(
            self.boundary, self.ndim, self.default_boundary
        )
        if self.space_order % 2 != 0 or self.space_order < 2:
            raise ValueError("space_order must be an even integer >= 2")
        if self.stencil not in STENCILS:
            raise ValueError(f"unknown stencil {self.stencil!r}, expected one of {STENCILS}")
        self.comp_stride = int(np.prod(self.Nx_padded))
        self.node_rows = self.ndim + (self.ncomp > 1)
        self.field_shape = (
            self.Nx_padded if self.ncomp == 1 else (self.ncomp, *self.Nx_padded)
        )
        if self.devices is not None and not ON_GPU:
            raise ValueError(
                f"devices {self.devices} name GPUs, but cuwave runs on the CPU"
            )
        # flatten_indices accumulates in int32, so the whole field has to address in it
        if self.devices is None and self.ncomp * self.comp_stride >= 2**31:
            raise ValueError(
                f"{self.ncomp} x {self.comp_stride} nodes overflow the int32 flat "
                f"index; coarsen the grid"
            )
        if self.pml is not None:
            validate_pml(self)
        for name in self.gradients:
            if name not in GRADIENTS or getattr(self, name, None) is None:
                raise ValueError(
                    f"gradients names {name!r}: differentiable are the fields of "
                    f"{GRADIENTS} this {type(self).__name__} sets"
                )

    def pml_slabs(self) -> list[tuple]:
        """(d, lo, hi, profile, plane) per lined axis, `plane` the nodes of one slab row."""
        total = int(np.prod(self.Nx_padded))
        widths, profiles = pml_widths(self), pml_profiles(self)
        return [
            (d, lo, hi, profile, total // self.Nx_padded[d])
            for d, ((lo, hi), profile) in enumerate(zip(widths, profiles))
            if profile is not None
        ]

    def adjoint_mass_factor(self) -> float:
        """Scale of the inertia gradient density: `1 / dt**2`, the residual's own."""
        return 1.0 / self.dt**2

    def damping_gradient_args(self, grads: dict) -> list:
        """The damping accumulator and its density's scale, `dt / 2` the inertia's, if `gradients` names it."""
        if "damping" not in self.gradients:
            return []
        scale = 0.5 * self.dt * self.adjoint_mass_factor()
        return [grads["damping"], self.dtype(scale)]

    def define_step(self, kernels: cp.RawModule, mat: dict) -> Callable:
        """Closure launching the finite-difference step kernel over (u0, u1, u2)."""
        fd_kernel = kernels.get_function("fd_kernel")
        grid, block = grid_block(self)
        args = [None, None, None, *self.step_kernel_args(mat)]
        if self.masked:
            cells = domain_cells(self)
            tiles = domain_tiles(self, cells)
            grid = (tiles.shape[0],)
            args += [cells, tiles]
        args += axis_geometry(self, self.step_factors())

        def fd_step(u0, u1, u2):
            args[0], args[1], args[2] = u0, u1, u2
            fd_kernel(grid, block, args)
            return u2

        return fd_step

    def define_adjoint_step(
        self, kernels: cp.RawModule, sens_kernels: cp.RawModule, mat: dict
    ) -> Callable:
        """Closure stepping the adjoint field: `define_step`, wherever that is its own transpose."""
        return self.define_step(kernels, mat)

    def define_blocked_step(
        self, mat: dict, source: Source, sensors: cpt.NDArray[cp.int32] | None
    ) -> Blocked | None:
        """The step advancing several steps a launch, None for a class without one."""
        return None


# ----------------------------------- kernel helpers ----------------------------------
COMMON_PATH = Path(__file__).parent / "kernels" / "common.cuh"


def compile_kernels(
    sim: Simulation, path: Path | None = None, *, flags: tuple[str, ...] = ()
) -> cp.RawModule:
    """Compile `path` for `sim` and the extra `-D` `flags`, defaulting to its own source, stencil table injected."""
    path = sim.kernel_path if path is None else path
    options = ["--use_fast_math", f"-DNDIM={sim.ndim}", *sim.compile_flags, *flags]
    if sim.precision == "float32":
        options.append("-DUSE_FLOAT")
    # injected as source, so the module cache keys on the order without a -D flag
    code = preamble(sim.space_order, sim.stencil) + COMMON_PATH.read_text() + Path(path).read_text()
    return cp.RawModule(code=code, options=tuple(options))


def grid_block(sim: Simulation) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """CUDA (grid, block) dimensions for `sim`, fastest axis mapped to x."""
    # map the fastest axis to grid/block x, the next to y, the next to z
    extent = sim.Nx_padded
    block = tuple(sim.threads[::-1])
    grid = tuple(
        (extent[d] + sim.threads[d] - 1) // sim.threads[d] for d in range(sim.ndim)
    )[::-1]
    return grid, block


DEEP = 1 << 30  # the cell code of a node whose stencil never reaches the wall
DIRICHLET = 7  # the radius code of a cell open onto a node held at zero


def stepped_nodes(sim: Simulation) -> cpt.NDArray[cp.bool_]:
    """The nodes the step updates: `domain` (all by default) less `dirichlet`."""
    stepped = cp.ones(sim.Nx_padded, dtype=cp.bool_)
    if sim.domain is not None:
        stepped &= sim.domain
    if sim.dirichlet is not None:
        stepped &= ~sim.dirichlet
    return stepped


def domain_cells(sim: Simulation) -> cpt.NDArray[cp.int32]:
    """Per stepped node, the radii of its two cells along each axis, packed.

    A cell's stencil may only reach stepped nodes, so its radius is capped by the run
    of them on either side, which is zero for the cell leaving them: that is the
    zero-flux wall, unless the node across is `dirichlet`, which leaves the cell open
    onto a zero at its midpoint (`DIRICHLET`), where the Neumann wall sits too. The code is 0 for a node not stepped,
    `DEEP` where every radius is the full one, and otherwise (rp | rm << 3) << 6 * axis.
    """
    R = sim.space_order // 2
    if R >= DIRICHLET:
        raise ValueError(
            f"space_order {sim.space_order} overflows the 3-bit cell radius"
        )
    interior = tuple(slice(1, n - 1) for n in sim.Nx)
    # ghost nodes count as stepped, so the closure at the box walls is unchanged
    inside = cp.ones(sim.Nx_padded, dtype=cp.bool_)
    inside[interior] = stepped_nodes(sim)[interior]
    held = cp.zeros(sim.Nx_padded, dtype=cp.bool_)
    if sim.dirichlet is not None:
        held[interior] = sim.dirichlet[interior]

    # `mask` k nodes along axis d, `fill` past the array
    def shifted(mask, d, k, fill):
        window = [slice(R, R + n) for n in sim.Nx_padded]
        window[d] = slice(R + k, R + k + sim.Nx_padded[d])
        return cp.pad(mask, R, constant_values=fill)[tuple(window)]

    code = cp.zeros(sim.Nx_padded, dtype=cp.int32)
    deep = inside.copy()
    for d in range(sim.ndim):
        shape = [1] * sim.ndim
        shape[d] = -1
        a = cp.arange(sim.Nx_padded[d]).reshape(shape)
        wall = cp.minimum(R, cp.minimum(a, sim.Nx[d] - 1 - a))  # graded at a cut

        def run(sign):
            count, on = cp.zeros(sim.Nx_padded, cp.int32), cp.ones_like(inside)
            for k in range(1, R + 1):
                on &= shifted(inside, d, sign * k, True)
                count += on & (k <= wall)
            return count

        up, down = run(1), run(-1)
        rp = cp.minimum(wall, cp.minimum(1 + down, up))
        rm = cp.minimum(wall, cp.minimum(down, 1 + up))
        rp = cp.where((rp == 0) & shifted(held, d, 1, False), DIRICHLET, rp)
        rm = cp.where((rm == 0) & shifted(held, d, -1, False), DIRICHLET, rm)
        code |= (rp | rm << 3) << (6 * d)
        deep &= (rp == wall) & (rm == wall)
    code = cp.where(deep, DEEP, code)
    return cp.where(inside, code, 0).astype(cp.int32)


def domain_tiles(
    sim: Simulation, cells: cpt.NDArray[cp.int32]
) -> cpt.NDArray[cp.int32]:
    """The tiles holding any stepped node, in C order, one packed int each.

    A block index takes 10 bits an axis with the fastest lowest, and bit 30 marks a
    tile holding a node that is not `DEEP`, the only tiles that read `cells`.
    """
    grid = [-(-n // t) for n, t in zip(sim.Nx_padded, sim.threads)]
    if max(grid) > 1024:
        raise ValueError(f"{grid} blocks per axis overflow the 10-bit tile packing")
    interior = tuple(slice(1, n - 1) for n in sim.Nx)
    within = tuple(range(1, 2 * sim.ndim, 2))

    # per tile, with the nodes the kernel never steps filled so they decide nothing
    def reduce(fill, test):
        tiled = cp.full([g * t for g, t in zip(grid, sim.threads)], fill, cp.int32)
        tiled[interior] = cells[interior]
        tiled = tiled.reshape([s for g, t in zip(grid, sim.threads) for s in (g, t)])
        return test(tiled).any(axis=within)

    occupied = reduce(0, lambda t: t != 0)
    wall = reduce(DEEP, lambda t: t != DEEP)
    blocks = cp.argwhere(occupied).astype(cp.int32)
    tiles = wall[tuple(blocks.T)].astype(cp.int32) << 30
    for d in range(sim.ndim):
        tiles |= blocks[:, d] << (10 * (sim.ndim - 1 - d))
    return tiles


def slab_grid(lo: int, hi: int, plane: int, reach: int = 0) -> tuple[int]:
    """1D grid over a slab of `lo + hi` rows, each lined side grown `reach` rows inward."""
    rows = (lo + reach if lo else 0) + (hi + reach if hi else 0)
    return (-(-rows * plane // PML_THREADS),)


def define_pair_pml(
    sim: Simulation,
    kernels: cp.RawModule,
    first: str,
    scratch: cpt.NDArray,
    first_args: list,
    update_args: list,
    adjoint: bool,
) -> tuple[Callable, Callable]:
    """Closures adding each lined axis' pml terms to a two-pass step, after each pass.

    Forwards, every derivative of either pass carries its memory. The adjoint pushes
    each memory back through the other pass, so its launches reach `radius` rows past
    the slab, and a third settles the first pass' memory once the update has read it.

    Args:
        sim: a staggered simulation, its first pass writing `scratch` from the field.
        kernels: the compiled module holding the `pml_<first>`, `pml_force` and
            `pml_adjoint_*` kernels.
        first: the name of the first pass, "stress" or "curl".
        scratch: the stress or curl the first pass writes and the update reads.
        first_args: the material arguments the first pml kernel takes after `scratch`.
        update_args: those the force kernel takes after `scratch`.
        adjoint: whether to push the memory back, the transpose of the forward terms.

    Returns:
        (first_step(u1), update_step(u1, u2)), to launch after the matching pass.
    """
    prefix = "pml_adjoint_" if adjoint else "pml_"
    first_kernel = kernels.get_function(f"{prefix}{first}_kernel")
    force_kernel = kernels.get_function(f"{prefix}force_kernel")
    memory_kernel = kernels.get_function("pml_adjoint_memory_kernel")
    cs = np.int32(sim.comp_stride)
    inv_dx = axis_geometry(sim, [sim.dtype(1.0 / d) for d in sim.dx])
    factors = axis_geometry(sim, sim.step_factors())
    reach = sim.space_order // 2 if adjoint else 0
    firsts, forces, memories, state = [], [], [], []
    for d, lo, hi, profile, plane in sim.pml_slabs():
        # the first pass' memory per component, then the update's per component
        aux = cp.zeros((2 * sim.ndim, (lo + hi) * plane), dtype=sim.dtype)
        state.append(aux)
        slab = [aux, profile, np.int32(d), np.int32(lo), np.int32(hi)]
        grid = slab_grid(lo, hi, plane, reach)
        firsts.append((grid, [None, scratch, *first_args, *slab, *inv_dx]))
        forces.append((grid, [None, None, scratch, *update_args, *slab, *factors]))
        if adjoint:
            memories.append((slab_grid(lo, hi, plane), [scratch, cs, *slab, *factors]))

    def first_step(u1):
        for grid, args in firsts:
            args[0] = u1
            first_kernel(grid, (PML_THREADS,), args)

    def update_step(u1, u2):
        for grid, args in forces:
            args[0], args[1] = u1, u2
            force_kernel(grid, (PML_THREADS,), args)
        for grid, args in memories:
            memory_kernel(grid, (PML_THREADS,), args)

    # the state the step carries besides the field, for a checkpoint to copy
    first_step.memory = state
    return first_step, update_step


def axis_geometry(sim: Simulation, factors: list | None = None) -> list:
    """Interleave `factors` with axis extents and strides, in the layout the kernels expect."""
    # kernel args after the material arrays: f0, N0, [f1, N1, s0], [f2, N2, s1]
    geom = []
    for d in range(sim.ndim):
        geom += [] if factors is None else [factors[d]]
        geom += [sim.Nx[d]] + ([sim.strides[d - 1]] if d else [])
    return geom


# ----------------------------------- time marching -----------------------------------
CHUNK = 24  # steps per captured graph, a multiple of every rotation period (2, 3)


# a record of this dtype holds bfloat16: the high half of each float32
BFLOAT16 = np.dtype(np.uint16)


def narrow(values: cpt.NDArray, dtype: npt.DTypeLike) -> cpt.NDArray:
    """`values` stored as `dtype`, rounded to the nearest even bfloat16 for `BFLOAT16`."""
    if np.dtype(dtype) != BFLOAT16:
        return values.astype(dtype, copy=False)
    bits = values.astype(cp.float32).view(cp.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(cp.uint16)


def widen(values: cpt.NDArray, dtype: npt.DTypeLike) -> cpt.NDArray:
    """Inverse of `narrow`: a stored record read back as `dtype`."""
    if values.dtype != BFLOAT16:
        return values.astype(dtype, copy=False)
    return (values.astype(cp.uint32) << 16).view(cp.float32).astype(dtype)


@dataclass
class Window:
    """A record `march` stages for a graph: `step` reads or writes it at row t + offset.

    An input loads the `halo` rows past each chunk as well; a store window writes its
    rows `halo ..` back and, if it also loads, loads only the `halo` rows it starts from.
    A record stored narrower than the kernels read it names their `dtype`, and the
    staging converts it both ways (`narrow`, `widen`).
    """

    record: cpt.NDArray
    halo: int = 0
    load: bool = True
    store: bool = False
    dtype: npt.DTypeLike | None = None

    def __post_init__(self) -> None:
        """An output only stores, so `store=True` alone clears `load`."""
        self.load = self.load and (not self.store or self.halo > 0)
        self.dtype = np.dtype(self.record.dtype if self.dtype is None else self.dtype)

    @property
    def converts(self) -> bool:
        """Whether the record is stored in another dtype than the kernels read."""
        return self.dtype != self.record.dtype


def march(
    N: int, step: Callable, windows: list[Window] = (), state: list = ()
) -> None:
    """Call `step(t, *records)` for t in range(N), replaying chunks as a captured graph.

    Per-step host work is the launch itself, which on a small grid outweighs the kernel,
    so `CHUNK` steps are captured once and replayed. `step` may launch kernels only,
    rotate its slots by t modulo a divisor of `CHUNK`, and touch each window's record
    at rows t .. t + halo. A graph addresses fixed memory, so the windows are staged
    through buffers of `CHUNK + halo` rows, and only while they fit in L2 (there the
    staging copy is free); past that the kernels outweigh the launch anyway, and only
    a converting window is still staged.

    Args:
        N: the number of steps.
        step: launches step t, taking the windows' records in order.
        windows: the records `step` reads or writes per step, each a `Window`.
        state: the arrays the march carries between steps besides a stored window's
            halo rows, which a subdomain exchanges every `EVERY` steps.
    """
    size = EVERY if active() else CHUNK
    chunk = min(size, N)
    carried = [w for w in windows if w.store and w.halo]

    def refresh(t):
        exchange([*state, *(w.record[t : t + w.halo] for w in carried)])

    shapes = [(chunk + w.halo, *w.record.shape[1:]) for w in windows]
    nbytes = sum(int(np.prod(s)) * w.dtype.itemsize for s, w in zip(shapes, windows))
    graphed = ON_GPU and N >= 2 * size
    graphed = graphed and nbytes <= cp.cuda.Device().attributes["L2CacheSize"]
    if not graphed and not any(w.converts for w in windows):
        for t in range(N):
            step(t, *(w.record for w in windows))
            if (t + 1) % chunk == 0 or t == N - 1:
                refresh(t + 1)
        return

    staging = [cp.empty(s, dtype=w.dtype) for s, w in zip(shapes, windows)]
    if graphed:
        # non-blocking, so legacy-stream work of another thread cannot join the capture
        capture = cp.cuda.Stream(non_blocking=True)
        with capture:
            capture.begin_capture()
            for k in range(size):
                step(k, *staging)
            graph = capture.end_capture()
    for start in range(0, N, chunk):
        count = min(chunk, N - start)
        for w, buf in zip(windows, staging):
            if w.load:
                rows = w.halo if w.store else count + w.halo
                buf[:rows] = widen(w.record[start : start + rows], w.dtype)
        if graphed and count == size:
            graph.launch()
        else:
            for k in range(count):
                step(k, *staging)
        for w, buf in zip(windows, staging):
            if w.store:
                rows = slice(start + w.halo, start + w.halo + count)
                w.record[rows] = narrow(buf[w.halo : w.halo + count], w.record.dtype)
        refresh(start + count)


# -------------------------------- simulation functions -------------------------------
def _define_transfer(
    sim: Simulation,
    name: str,
    position: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    *extra: cpt.NDArray,
) -> Callable:
    """Closure launching transfer kernel `name` between `u` and row t of a record."""
    if sim.masked:
        inside = stepped_nodes(sim)[tuple(grid_rows(sim, position))]
        if not bool(inside.all()):
            raise ValueError(f"{name} reaches a node that is never stepped")
    kernel = kernels.get_function(name)
    threads = 256
    num = position.shape[1]
    blocks = ((num + threads - 1) // threads,)
    # the whole (N, num) record plus a row offset, not a row view
    args = [None, None, np.int32(0), flatten_indices(sim, position), np.int32(num)]
    args += extra

    def transfer_step(u, record, t_index):
        args[0], args[1] = u, record
        args[2] = np.int32(t_index * num)
        kernel(blocks, (threads,), args)
        return u

    return transfer_step


def define_excitation(
    sim: Simulation,
    position: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    mat: dict,
) -> Callable:
    """Closure adding row `t_index` of an (N, num_sources) signal into `u` at `position`."""
    weight = sim.excitation_weights(mat, flatten_indices(sim, position))
    return _define_transfer(sim, "excitation_kernel", position, kernels, weight)


def define_adjoint_excitation(
    sim: Simulation,
    sensors: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    mat: dict,
    grads: dict,
) -> Callable:
    """Closure adding row `t_index` of the adjoint signal into `l2`, and its share of the inertia gradient against `u1`."""
    lin_index = flatten_indices(sim, sensors)
    kernel = kernels.get_function("adjoint_excitation_kernel")
    threads = 256
    num = sensors.shape[1]
    blocks = ((num + threads - 1) // threads,)
    args = [None, None, np.int32(0), lin_index, np.int32(num)]
    args += [sim.excitation_weights(mat, lin_index), grads["mass"], None]
    args.append(sim.dtype(sim.adjoint_mass_factor()))
    if "damping" in sim.gradients:
        # the accumulator's length folds the components onto the node, or keeps them
        args += [*sim.damping_gradient_args(grads), np.int32(grads["damping"].size)]

    def adjoint_excitation_step(l2, signal, u1, t_index):
        args[0], args[1], args[7] = l2, signal, u1
        args[2] = np.int32(t_index * num)
        kernel(blocks, (threads,), args)
        return l2

    return adjoint_excitation_step


def define_get_signal(
    sim: Simulation, sensors: cpt.NDArray[cp.int32], kernels: cp.RawModule
) -> Callable:
    """Closure writing row `t_index` of the (N, num_sensors) record `um` from `u`."""
    return _define_transfer(sim, "get_signal_kernel", sensors, kernels)


def define_set_signal(
    sim: Simulation, sensors: cpt.NDArray[cp.int32], kernels: cp.RawModule
) -> Callable:
    """Closure writing `u` at `sensors` back from row `t_index`, restoring rather than adding."""
    return _define_transfer(sim, "set_signal_kernel", sensors, kernels)


def define_dft(
    sim: Simulation,
    position: cpt.NDArray[cp.int32],
    kernels: cp.RawModule,
    acc: cpt.NDArray,
) -> Callable:
    """Closure adding `u` at `position`, times row `t_index` of a phase table, into `acc`.

    Args:
        sim: the simulation whose field is transformed.
        position: (node_rows, num) grid indices to transform at.
        kernels: the compiled forward module.
        acc: (rows, num) accumulator the caller zeroes, one row per table column.

    Returns:
        `dft_step(u, table, t_index)`, `table` an (N, rows) record of the phase
        factors, so a running DFT stays inside a captured graph.
    """
    kernel = kernels.get_function("dft_kernel")
    threads = 256
    num = position.shape[1]
    rows = acc.shape[0]
    blocks = ((num + threads - 1) // threads,)
    args = [None, acc, None, np.int32(0), flatten_indices(sim, position)]
    args += [np.int32(num), np.int32(rows)]

    def dft_step(u, table, t_index):
        args[0], args[2] = u, table
        args[3] = np.int32(t_index * rows)
        kernel(blocks, (threads,), args)
        return u

    return dft_step


@decomposable
def simulate(
    sim: Simulation,
    source: Source,
    indicator: cpt.NDArray,
    sensors: cpt.NDArray[cp.int32] | None = None,
    record_every: int | None = None,
) -> cpt.NDArray | tuple:
    """Run `sim` forward under `source` and material `indicator`.

    Args:
        sim: the simulation to step, which fixes the grid and the kernels compiled.
        source: the shot to inject, its signal an (N, num_sources) record.
        indicator: the design field the materials are built from.
        sensors: (ndim, num_sensors) grid indices to record at, or None for no record.
        record_every: snapshot the interior field every this many steps, or None.

    Returns:
        the final interior field, followed by the (N, num_sensors) record when
        `sensors` is given and the stacked host snapshots when `record_every` is.
    """
    U = cp.zeros((2, *sim.field_shape), dtype=sim.dtype)

    mat = sim.build_materials(indicator)
    kernels = compile_kernels(sim)
    fd_step = sim.define_step(kernels, mat)
    bc_step = define_boundary(sim, kernels)
    excitation_step = define_excitation(sim, source.position, kernels, mat)
    windows = [Window(source.signal)]
    if sensors is not None:
        get_signal = define_get_signal(sim, sensors, kernels)
        um = cp.zeros((sim.N, sensors.shape[1]), dtype=sim.dtype)
        windows.append(Window(um, store=True))
    interior = (Ellipsis, *(slice(0, n) for n in sim.Nx))

    # several steps a launch where there is a blocked step and memory for its pair
    blocked = None
    if record_every is None and not active():
        blocked = sim.define_blocked_step(mat, source, sensors)
    if blocked is not None:
        try:
            spare = cp.zeros_like(U)
        except cp.cuda.memory.OutOfMemoryError:
            blocked = None
    # else the step, the excitation and the refill in fewer launches where it can
    folded = sim.define_folded_step(kernels, mat, source) if blocked is None else None

    # U[t % 2] takes u^t over u^(t - 2), so the rotation is a function of t alone
    def step(t, signal, um=None):
        if folded is not None:
            u = folded(U[t % 2], U[1 - t % 2], U[t % 2], signal, t)
        else:
            u = fd_step(U[t % 2], U[1 - t % 2], U[t % 2])
            excitation_step(u, signal, t)
            bc_step(u)
        if um is not None:
            get_signal(u, um, t)

    if blocked is not None:
        # whole blocks alternate between U and a second pair, the rest step by step
        S = blocked.steps
        if CHUNK // 2 % S:
            raise ValueError(f"a blocked step of {S} steps must divide CHUNK / 2")
        pairs = (U, spare)

        def blocked_step(t, signal, um=None):
            if t % S == 0:
                launch = t // S % 2
                blocked.step(pairs[launch], pairs[1 - launch], t, signal, um)

        # the launches through the graphs, then the steps left over
        full = sim.N - sim.N % S
        if full:
            march(full, blocked_step, windows)
        U = pairs[full // S % 2]
        for t in range(full, sim.N):
            step(t, *(w.record for w in windows))
    # else every step through the graphs, or one by one for the snapshots
    elif record_every is None:
        march(sim.N, step, windows, [U, *getattr(fd_step, "memory", [])])
    else:
        snapshots = []
        for t in range(sim.N):
            step(t, *(w.record for w in windows))
            if t % record_every == 0:
                snapshots.append(cp.asnumpy(U[t % 2][interior]))

    out = (U[(sim.N - 1) % 2][interior],)
    if sensors is not None:
        out += (um,)
    if record_every is not None:
        out += (np.stack(snapshots),)
    return out if len(out) > 1 else out[0]
