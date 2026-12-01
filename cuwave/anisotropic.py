"""Cell-assembled elasticity, the collocated sibling of the staggered `ElasticWave`.

The stencil is a 9-point one in 2D and 27-point in 3D, gathered cell by cell rather
than axis by axis, since a variable-coefficient elastic operator couples the components
through mixed derivatives that a per-axis flux cannot carry. Its coefficients are
derived as `-B^T C B` with `C` on the cell, which is what makes the operator exactly
symmetric for a varying material, never differentiates the material, leaves the
leapfrog reversible, and makes a traction-free surface the natural condition of the
interior-cell sum. `C` is any symmetric Voigt matrix, which is what earns this scheme
its keep next to the staggered one: order 2 only, but collocated components and a
general anisotropy.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .backend import ON_GPU, cp, cpt
from .boundary import Clamped, Traction, faces_with, pml_widths
from .elastic import voigt
from .wave import (
    PAIRS,
    PML_THREADS,
    Blocked,
    LaunchSlots,
    Simulation,
    Source,
    apply_cell_weights,
    axis_geometry,
    blocked_launches,
    compile_kernels,
    covering_hits,
    flatten_indices,
    grid_block,
    owner_hits,
    slab_grid,
    tile_counts,
    tile_lists,
)

KERNEL_PATH = Path(__file__).parent / "kernels" / "anisotropic.cu"
SENSITIVITY_PATH = Path(__file__).parent / "kernels" / "anisotropic_sensitivity.cu"
# candidates (tile, thread rows, steps) of the 2D blocked step: the first with the fewest waves
BLOCKED = (((32, 32), 32, 6), ((32, 32), 32, 4), ((32, 64), 16, 6))
BLOCKED_WAVES = 1  # the waves of tiles the blocked step pays to
LARGE_BLOCKED = ((32, 128), 8, 4)  # for fields past twice L2


# -------------------------------------- helpers --------------------------------------
def corner_bits(ndim: int) -> list[tuple[int, ...]]:
    """The `2**ndim` nodes of a cell, node `c` having bit `d` set on the plus side of axis `d`."""
    return [tuple((c >> d) & 1 for d in range(ndim)) for c in range(2**ndim)]


def cell_stencil(
    ndim: int, dx: tuple[float, ...], C: npt.NDArray
) -> npt.NDArray[np.float64]:
    """One cell's contribution to the nodal stencil, ordered (node, component).

    Built as `sum_q w_q B_q^T C B_q` over the cell, `B` the discrete symmetric gradient
    on the `2**ndim` corners, so the assembled operator is symmetric by construction
    rather than by inspection. The entries collapse to the 9-point (27-point in 3D)
    finite difference stencil

        f_x = (lame + 2 mu) [M_y * D2_x] u_x + mu [M_x * D2_y] u_x
              + (lame + mu) [D_x * D_y] u_y

    with the second difference `D2` = (1, -2, 1), the centred first difference `D` and
    the transverse average `M` = (1, 4, 1) / 6. That average is the only departure from
    the textbook elastic stencil, and it is what removes the checkerboard from the null
    space: one quadrature point per axis would give (1, 2, 1) / 4 and leave it there as
    an undamped hourglass mode.

    Args:
        ndim: dimensionality of the cell.
        dx: cell side per axis.
        C: (voigt, voigt) symmetric stiffness matrix, from `elastic.voigt` or the
            caller.

    Returns:
        the (n * ndim, n * ndim) matrix for `n = 2**ndim`, node `c` and component `i`
        occupying row `c * ndim + i`, `c` running over the corners in `corner_bits`
        order.
    """
    corners = corner_bits(ndim)
    nloc = len(corners) * ndim
    nodes, weights = np.polynomial.legendre.leggauss(2)
    nodes = 0.5 * (nodes + 1.0)
    weights = 0.5 * weights * float(np.prod(dx)) ** (1.0 / ndim)
    K = np.zeros((nloc, nloc))
    for point in itertools.product(range(2), repeat=ndim):
        weight = float(np.prod([weights[q] for q in point]))
        value = [(1.0 - nodes[q], nodes[q]) for q in point]
        dN = np.zeros((len(corners), ndim))
        for m, entry in enumerate(corners):
            for k in range(ndim):
                term = (-1.0, 1.0)[entry[k]] / dx[k]
                for axis in range(ndim):
                    if axis != k:
                        term *= value[axis][entry[axis]]
                dN[m, k] = term
        B = np.zeros((len(PAIRS[ndim]), nloc))
        for r, (axis_k, axis_l) in enumerate(PAIRS[ndim]):
            for m in range(len(corners)):
                if axis_k == axis_l:
                    B[r, m * ndim + axis_k] += dN[m, axis_k]
                else:
                    B[r, m * ndim + axis_l] += dN[m, axis_k]  # engineering shear
                    B[r, m * ndim + axis_k] += dN[m, axis_l]
        K += weight * (B.T @ C @ B)
    return K


def backward_axes(C: npt.NDArray, ndim: int, samples: int = 4096) -> list[int]:
    """Axes along which a wave of the Voigt `C` runs against its phase, sampled over directions."""
    row = np.zeros((ndim, ndim), dtype=int)
    for r, (k, m) in enumerate(PAIRS[ndim]):
        row[k, m] = row[m, k] = r
    T = C[row[:, :, None, None], row[None, None]]
    n = np.random.default_rng(0).standard_normal((samples, ndim))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    _, v = np.linalg.eigh(np.einsum("ikjl,nk,nl->nij", T, n, n))
    # the group velocity of each mode, up to its positive 1 / (2 omega)
    group = np.einsum("nip,imjl,nl,njp->npm", v, T + T.transpose(0, 3, 2, 1), n, v)
    group /= np.linalg.norm(group, axis=2, keepdims=True)
    return [d for d in range(ndim) if (n[:, None, d] * group[..., d]).min() < -1e-6]


def cell_average(sim: Simulation, field: cpt.NDArray) -> cpt.NDArray:
    """Harmonic mean of `field` over the `2**ndim` corners of a cell, at its low corner.

    Harmonic and not arithmetic for the reason the scalar flux uses it: it keeps the
    cell stiffness single valued across a material jump, and it is what holds the
    stable timestep together at a high contrast, where a light node borders a stiff
    cell.
    """
    out = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
    safe = cp.maximum(field, cp.finfo(sim.dtype).tiny)
    inner = tuple(slice(0, n - 1) for n in sim.Nx)
    for corner in corner_bits(sim.ndim):
        shifted = tuple(slice(b, n - 1 + b) for b, n in zip(corner, sim.Nx))
        out[inner] += 1.0 / safe[shifted]
    out[inner] = 2.0**sim.ndim / out[inner]
    return out


# ------------------------------- discretization setup --------------------------------
@dataclass
class AnisotropicElasticWave(Simulation):
    """Cell-assembled elasticity, parametrized by a density-scaling indicator gamma.

    Both wave speeds are held fixed and gamma scales the density, so
    `C = gamma * rho0 * C` scales inertia and stiffness alike and the stable timestep
    does not move with the design. `C` overrides the isotropic Voigt matrix with an
    anisotropic one at gamma = 1, which the cell assembly carries where the staggered
    scheme cannot. Order 2 only: the cell gather costs `(2r)**(2 ndim)` per node, so a
    wide stencil belongs to `ElasticWave`.
    """

    density: float = None  # background density rho0
    wavespeed_p: float = None  # pressure wave speed
    wavespeed_s: float = None  # shear wave speed
    plane: str = "strain"  # "strain" or "stress", 2D only
    C: npt.NDArray | None = None  # (voigt, voigt) stiffness at gamma = 1, or isotropic

    kernel_path = KERNEL_PATH
    sensitivity_path = SENSITIVITY_PATH
    default_boundary = Traction
    gradient_names = ("mass", "stiff", "cell")
    accepts_pml = True
    pml_shifted = True
    pml_walls = (Clamped,)

    @property
    def ncomp(self) -> int:
        """One displacement component per axis."""
        return self.ndim

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """The shared flags and `-DSTENCIL_KEY`, so modules alike but for the table never share `STENCIL`."""
        table = np.append(np.asarray(self.dx, dtype=float), self.stiffness_matrix())
        key = hashlib.sha256(table.tobytes()).hexdigest()[:16]
        return super().compile_flags + (f"-DSTENCIL_KEY={key}",)

    def __post_init__(self) -> None:
        """Validate the material, the 2D plane assumption and the order, then derive the grid."""
        super().__post_init__()
        if None in (self.density, self.wavespeed_p, self.wavespeed_s):
            raise ValueError(
                "AnisotropicElasticWave requires density, wavespeed_p, wavespeed_s"
            )
        if self.plane not in ("strain", "stress"):
            raise ValueError(f"plane must be strain or stress: {self.plane}")
        if self.ndim == 3 and self.plane != "strain":
            raise ValueError("plane stress is a 2D reduction, not a 3D one")
        if self.space_order != 2:
            raise ValueError(
                f"the cell gather costs (2r)**(2 ndim) per node, so order "
                f"{self.space_order} belongs to the staggered ElasticWave"
            )
        self._stencil = None  # built once and reused across material rebuilds
        if self.wavespeed_s >= self.wavespeed_p:
            raise ValueError(
                f"wavespeed_s must be below wavespeed_p: "
                f"{self.wavespeed_s} >= {self.wavespeed_p}"
            )
        nvoigt = len(PAIRS[self.ndim])
        if self.C is not None:
            self.C = np.asarray(self.C, dtype=float)
            if self.C.shape != (nvoigt, nvoigt):
                raise ValueError(f"C must be ({nvoigt}, {nvoigt}): {self.C.shape}")
            if not np.allclose(self.C, self.C.T):
                raise ValueError("C must be symmetric")
            widths = pml_widths(self) if self.pml else []
            lined = [d for d, w in enumerate(widths) if sum(w)]
            backward = [d for d in backward_axes(self.C, self.ndim) if d in lined]
            if backward:
                raise ValueError(
                    f"C carries a wave against its phase along axes {backward}, which "
                    f"a pml grows (Becache et al. 2003): use sponge"
                )

    @property
    def lame(self) -> float:
        """First Lame parameter `rho0 * (c_p**2 - 2 c_s**2)`."""
        return self.density * (self.wavespeed_p**2 - 2.0 * self.wavespeed_s**2)

    @property
    def shear(self) -> float:
        """Second Lame parameter `rho0 * c_s**2`."""
        return self.density * self.wavespeed_s**2

    def stiffness_matrix(self) -> npt.NDArray:
        """The Voigt stiffness at `gamma = 1`: `C`, or the isotropic one."""
        if self.C is not None:
            return self.C
        return voigt(self.ndim, self.lame, self.shear, self.plane)

    def stencil_table(self) -> cpt.NDArray:
        """Stencil table at `gamma = 1`: one cell's `-B^T C B`, flattened for the kernel."""
        if self._stencil is not None:
            return self._stencil
        K = cell_stencil(self.ndim, self.dx, self.stiffness_matrix())
        self._stencil = cp.asarray(K.ravel(), dtype=self.dtype)
        return self._stencil

    def cell_weights(self) -> cpt.NDArray:
        """Nodal cell weights W, halved once per wall the node sits on."""
        return apply_cell_weights(self, cp.ones(self.Nx_padded, dtype=self.dtype))

    def inverse_inertia(self, indicator: cpt.NDArray) -> cpt.NDArray:
        """Lumped `1 / (gamma rho0 V W)`, the mass the interior-cell assembly implies."""
        volume = float(np.prod(self.dx))
        mass = indicator * (self.density * volume) * self.cell_weights()
        return 1.0 / cp.maximum(mass, cp.finfo(self.dtype).tiny)

    def build_materials(self, indicator: cpt.NDArray) -> dict:
        """Lumped inverse inertia, the cell design field, and the stencil table."""
        minv = self.inverse_inertia(indicator)
        for face in faces_with(self, Clamped):
            wall = [slice(None)] * self.ndim
            wall[face // 2] = 1 if face % 2 == 0 else self.Nx[face // 2] - 2
            minv[tuple(wall)] = 0.0
        mat = {
            "minv": cp.ascontiguousarray(minv, dtype=self.dtype),
            "gamma": cp.ascontiguousarray(indicator, dtype=self.dtype),
            "cell": cell_average(self, indicator),
            "stencil": self.stencil_table(),
        }
        if self.damping is not None:
            mat["damping"] = self.damping
        return mat

    def step_kernel_args(self, mat: dict) -> tuple:
        """Material and component stride for the step kernel, whose table sits in its constant memory."""
        args = (mat["minv"], mat["cell"])
        if self.damping is not None:
            args += (mat["damping"], self.dtype(self.dt))
        return args + (np.int32(self.comp_stride),)

    def excitation_weights(
        self, mat: dict, lin_index: cpt.NDArray[cp.int32]
    ) -> cpt.NDArray:
        """Source weights `dt**2 / inertia`, the spatial node read off the folded index."""
        node = lin_index % np.int32(self.comp_stride)
        weight = mat["minv"].ravel()[node]
        if self.damping is not None:
            beta = 0.5 * weight * mat["damping"].ravel()[node] * self.dt
            weight = weight / (1.0 + beta)
        return (self.dtype(self.dt**2 * self.source_factor()) * weight).astype(
            self.dtype
        )

    def parametrization_jacobian(self, indicator: cpt.NDArray) -> tuple:
        """Gamma scales inertia and stiffness alike, so both derivatives are 1."""
        return 1.0, 1.0

    def define_step(self, kernels: cp.RawModule, mat: dict) -> Callable:
        """The cell step, followed by its pml terms if there are any."""
        passes = ("pml_cell", "pml_force")
        return self._define_pml(kernels, mat, passes)

    def define_blocked_step(
        self, mat: dict, source: Source, sensors: cpt.NDArray[cp.int32] | None
    ) -> Blocked | None:
        """The 2D step advancing several steps a launch, excitation and record included, else None.

        Each thread block loads a tile of both components with a halo of a node a step,
        gathers the cells and steps the tile in shared memory and writes back its core:
        bitwise the step, the excitation and the record launched one by one. Taken where
        launches bound the step (the candidate of `BLOCKED` with the fewest waves of
        tiles, while those stay within `BLOCKED_WAVES`) or DRAM does (`LARGE_BLOCKED`,
        fields past twice L2); else None, as in 1D and 3D, in float64, with a pml, a
        source or a sensor off the interior, or two sources or sensors on one point.
        """
        if self.ndim != 2 or self.precision != "float32" or self.pml is not None:
            return None
        if not ON_GPU or min(self.Nx) < 4:
            return None

        # launches bound a grid of a wave of tiles, DRAM one whose fields pass L2
        device = cp.cuda.Device().attributes
        sms = device["MultiProcessorCount"]
        waves = [
            -(-math.prod(tile_counts(self.Nx, b[0], b[2])) // sms) for b in BLOCKED
        ]
        fields = (3 * self.ndim + 2) * math.prod(map(int, self.Nx)) * 4
        if min(waves) <= BLOCKED_WAVES:
            tile, rows, steps = BLOCKED[waves.index(min(waves))]
        elif fields > 2 * device["L2CacheSize"]:
            tile, rows, steps = LARGE_BLOCKED
        else:
            return None
        core = [t - 2 * steps for t in tile]
        cores = tile_counts(self.Nx, tile, steps)

        # sources and sensors in the interior, none twice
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

        # a tile's sources wherever its nodes reach, its sensors where its core does
        hits = [
            covering_hits(points[0], tile, core, steps, cores),
            owner_hits(points[1], points[1], core),
        ]
        lists = []
        for hit, layer in zip(hits, layers):
            lists += tile_lists(hit, tile, core, steps, cores, layer)

        # the kernel, its stencil table copied in, u twice and the cell field
        flags = (f"-DSTEPS={steps}", f"-DTILE0={tile[0]}", f"-DTILE1={tile[1]}")
        kernels = compile_kernels(self, flags=(*flags, f"-DROWS={rows}"))
        table = kernels.get_global("STENCIL")
        cp.ndarray(mat["stencil"].shape, self.dtype, table)[...] = mat["stencil"]
        kernel = kernels.get_function("blocked_kernel")
        shared = 5 * (tile[0] + 2) * (tile[1] + 2) * 4
        if shared > device["MaxSharedMemoryPerBlockOptin"]:
            return None
        kernel.max_dynamic_shared_size_bytes = shared

        # the arguments, the pointers and the per-call values filled in per launch
        weights = self.excitation_weights(mat, sources)
        args = [None, None, None, None, mat["minv"], mat["cell"]]
        if self.damping is not None:
            args += [mat["damping"], self.dtype(self.dt)]
        args += [None, weights, np.int32(len(sources)), None, np.int32(len(targets))]
        args += [*lists, None]
        slots = LaunchSlots(len(args) - 10, len(args) - 7, len(args) - 1, None)
        args += [np.int32(self.comp_stride), *axis_geometry(self, self.step_factors())]
        launches = [(kernel, tuple(cores[::-1]), None)]
        return blocked_launches(steps, launches, (tile[1], rows), shared, args, slots)

    def define_adjoint_step(
        self, kernels: cp.RawModule, sens_kernels: cp.RawModule, mat: dict
    ) -> Callable:
        """The same step with the pml terms transposed, which breaks its symmetry."""
        passes = ("pml_adjoint_memory", "pml_adjoint_cell", "pml_adjoint_force")
        return self._define_pml(kernels, mat, passes)

    def _define_pml(self, kernels: cp.RawModule, mat: dict, passes: tuple) -> Callable:
        """The cell step, then each pass over every lined axis, all axes in one memory."""
        table = kernels.get_global("STENCIL")
        cp.ndarray(mat["stencil"].shape, self.dtype, table)[...] = mat["stencil"]
        fd_step = super().define_step(kernels, mat)
        if self.pml is None:
            return fd_step
        slabs = self.pml_slabs()
        sizes = [2 * self.ndim * (lo + hi) * plane for _, lo, hi, _, plane in slabs]
        starts = np.cumsum([0, *sizes])
        offsets = np.cumsum([0, *(slab[3].size for slab in slabs)])
        # per axis: rows lo and hi, then where its memory and profile start
        table = np.zeros((self.ndim, 4), dtype=np.int32)
        for k, (d, lo, hi, _, _) in enumerate(slabs):
            table[d] = lo, hi, starts[k], offsets[k]
        cv = float(np.prod(self.dx)) * self.stiffness_matrix().ravel()
        common = [
            cp.zeros(int(starts[-1]), dtype=self.dtype),
            mat["minv"],
            mat["cell"],
            cp.asarray(cv, dtype=self.dtype),
            self.dtype(self.dt**2),
            np.int32(self.comp_stride),
            cp.concatenate([slab[3].ravel() for slab in slabs]),
            cp.asarray(table.ravel()),
        ]
        geometry = axis_geometry(self, [self.dtype(1.0 / d) for d in self.dx])
        launches = [
            (
                kernels.get_function(f"{name}_kernel"),
                slab_grid(lo, hi, plane),
                [None, None, *common, np.int32(d), *geometry],
            )
            for name in passes
            for d, lo, hi, _, plane in slabs
        ]

        def pml_step(u0, u1, u2):
            fd_step(u0, u1, u2)
            for kernel, grid, args in launches:
                args[0], args[1] = u1, u2
                kernel(grid, (PML_THREADS,), args)
            return u2

        pml_step.memory = [common[0]]
        return pml_step

    def step_factors(self) -> list:
        """`dt**2`; the grid spacing already sits in the stencil table."""
        return [self.dtype(self.dt**2)] * self.ndim

    def source_factor(self) -> float:
        """Source scaling, unscaled since rho0 is already folded into the lumped inertia."""
        return 1.0

    def gradient_fields(self, mat: dict) -> dict[str, cpt.NDArray]:
        """Nodal accumulators plus the cell one the stiffness density lands in first."""
        grads = {
            name: cp.zeros(self.Nx_padded, dtype=self.dtype)
            for name in (*self.gradient_names, *self.gradients)
        }
        # the harmonic cell mean has a design dependent chain rule, so keep both fields
        grads["material"] = mat["cell"]
        grads["design"] = mat["gamma"]
        return grads

    def finalize_gradients(self, grads: dict, kernels: cp.RawModule) -> dict:
        """Weight the mass density by W and spread the cell density onto its corners."""
        apply_cell_weights(self, grads["mass"])
        cell_to_node = kernels.get_function("cell_to_node_kernel")
        grid, block = grid_block(self)
        cell_to_node(
            grid,
            block,
            [
                grads["stiff"],
                grads["cell"],
                grads["material"],
                grads["design"],
                self.dtype(1.0 / 2.0**self.ndim),
                *axis_geometry(self),
            ],
        )
        out = {"mass": grads["mass"], "stiff": grads["stiff"]}
        if "damping" in grads:
            out["damping"] = grads["damping"]  # the lumped inertia carries W already
        return out

    def define_gradient(
        self, kernels: cp.RawModule, mat: dict, grads: dict
    ) -> Callable:
        """Closure accumulating the nodal mass and cell stiffness densities."""
        gradient_kernel = kernels.get_function("gradient_kernel")
        grid, block = grid_block(self)
        # d(mass)/d(gamma) is rho0 V, the W of the lumping supplied by the epilogue
        mass_factor = self.dtype(self.density * float(np.prod(self.dx)) / self.dt**2)
        args = [grads["mass"], grads["cell"], None, None, None, None] + [
            mat["stencil"],
            mass_factor,
            *self.damping_gradient_args(grads),
            np.int32(self.comp_stride),
            *axis_geometry(self),
        ]

        def gradient_step(u0, u1, u2, l1):
            args[2], args[3], args[4], args[5] = u0, u1, u2, l1
            gradient_kernel(grid, block, args)

        return gradient_step

    def define_frechet(
        self, kernels: cp.RawModule, accs: dict, sign: float
    ) -> Callable:
        """Closure accumulating both quadratic densities of one field triplet, times `sign`."""
        frechet_kernel = kernels.get_function("frechet_kernel")
        grid, block = grid_block(self)
        volume = float(np.prod(self.dx))
        args = [accs["mass"], accs["cell"], None, None, None] + [
            self.stencil_table(),
            self.dtype(sign * self.density * volume / (2.0 * self.dt) ** 2),
            self.dtype(-sign),
            np.int32(self.comp_stride),
            *axis_geometry(self),
        ]

        def frechet_step(u0, u1, u2):
            args[2], args[3], args[4] = u0, u1, u2
            frechet_kernel(grid, block, args)

        return frechet_step

    def adjoint_weights(self, sensors: cpt.NDArray[cp.int32]) -> cpt.NDArray:
        """Ones: the lumped inertia already carries W, and dJ/du is nodal, not a density."""
        return cp.ones(sensors.shape[1], dtype=self.dtype)
