# AGENTS.md

This file provides guidance to coding agents (Claude Code, Codex, etc.) when working with code in this repository.

## What this is

CuWave is a differentiable finite-difference wave solver on one GPU or several. The forward solve is
CuPy + hand-written CUDA (`cp.RawModule`); the adjoint is hand-derived, not autodiff. Without
a GPU the same kernels run on the CPU (`cpu.py`, see *The CPU fallback* below). Torch
appears only in `cuwave/nn.py`, matplotlib only in `cuwave/postprocessing.py` and the
drivers. Applications: full waveform inversion and transient acoustic topology
optimization.

## Environment and commands

The project uses a dedicated virtualenv; the commands below assume it is active.

```bash
python -m pytest tests/ -q          # whole suite, ~20 s on a GPU
python -m pytest tests/sensitivity_test.py -q
python -m pytest \
    "tests/boundary_test.py::DispatchTest::test_mixed_faces_2D" -q
python examples/fwi/scalar2D_fwi_adam.py  # drivers are run directly
```

- Tests are `unittest` classes run under pytest. They take `cp` from `cuwave.backend`, so
  on a machine without a GPU (or under `CUWAVE_DEVICE=cpu`) the suite runs on the CPU;
  the GPU-only classes (blocked, fused, streamed, marched, folded steps, several devices)
  carry `skipUnless(ON_GPU)` and torch `skipUnless(HAS_TORCH)`, so check the pass/skip
  counts. A CPU run needs a C++ compiler with OpenMP and scipy, and takes far longer.
- `tests/cpu_test.py` pins `cpu.RawModule` to cupy's launch contract and, on a GPU
  machine, holds every equation's CPU `sensitivity` (a subprocess under
  `CUWAVE_DEVICE=cpu`) to the GPU's at float64 round-off.
- `ruff` is not a project dependency; run `ruff check` from wherever it is installed
  (88 columns). Do not run `ruff format`: the house-style banners sit at column 0 even
  inside a block, which the formatter would indent. `.cu` files are clang-format LLVM
  defaults, 80 columns.
- Installing torch here must use the cu128 index
  (`pip install torch --index-url https://download.pytorch.org/whl/cu128`); a plain
  `pip install torch` pulls CUDA 13 wheels that break `cupy-cuda12x` at first kernel launch.

## Style is defined by two skills — invoke them

- **`cu-code-style`** (shared, in `~/.claude/skills/`; its `cuwave.md` holds this repo's part) before writing or editing any `.py` or `.cu`.
- **`cuwave-docs-style`** before writing or editing anything in `docs/`.

They are authoritative and detailed (banner arithmetic, docstring register, import aliases,
kernel conventions). Do not infer the style from a single file instead of reading them.

## Architecture

### The grid contract (crosses every module)

- `Simulation.Nx` is the **logical** extent per axis, **ghost nodes included**. Node 0 and
  node `Nx[d]-1` are ghosts, so the interior is `1 .. Nx[d]-2` and the physical domain
  length is `(Nx[d]-3) * dx[d]`. `grid_coords` puts the origin at node 1.
- `Simulation.Nx_padded` is the **array** shape: the fastest (last) axis rounded up to a
  multiple of 32 for coalesced access. Every device field is allocated at `Nx_padded`;
  kernels are launched over `Nx_padded` but receive `Nx`, so one interior guard retires both
  the ghost ring and the padding tail.
- Kernel arg tails are always ordered `f0, N0 [, f1, N1, s0] [, f2, N2, s1]` — per-axis
  factor, logical extent, stride of the *previous* axis. `wave.axis_geometry` packs it;
  `boundary.py` and `sensitivity.py` reproduce the same ordering by hand.
- Sources and sensors live on **interior** nodes; `sensitivity` raises if they don't
  (`require_interior`), because a ghost node carries no equation and corrupts the gradient.
- The pressure walls (`Neumann`, `Dirichlet`) mirror as deep as the stencil reaches, but
  only one ghost layer is **stored**: the step reads the `R - 1` layers past it off their
  mirror about the wall node (`mirror_node` in `common.cuh`, odd on `-DDIRICHLET_FACES`),
  so every node keeps the full radius and the wall keeps the interior order. A Dirichlet
  wall node is held at zero by the step and the refill, and read as zero by the adjoint,
  so a source there is refused (`require_off_held_walls`). A path that stages its taps (stream, tiles,
  marches) loads the layers past the ring from the mirror and refills all `R` per step.

### Forward solve (`wave.py` framework + one module per equation)

`wave.py` is the framework only: the grid contract, `compile_kernels`, the `define_*`
closure factories and `simulate`. Every equation family is a `Simulation` subclass in its
own module, paired with its own `kernels/<name>.cu` and `kernels/<name>_sensitivity.cu`,
and names them through `kernel_path` / `sensitivity_path` / `default_boundary`. A new
equation is a new module, never an addition to `wave.py`.

Dataclass hierarchy, each level adding one thing:

`Simulation` (grid, dt, precision, `space_order`, `boundary`, `compile_flags`)
→ `scalar.PressureWave` (nodal `stiff`/`minv` fields, optional damping)
→ `ScalarWave` (constant `wavespeed`/`density`, indicator gamma scales both mass and
stiffness — hence `derive_inertia = True`, `minv` never formed) and `AcousticWave`
(two-phase TATO interpolation between `rho1/kappa1` and `rho2/kappa2`).

A subclass supplies four hooks the solver and adjoint both call: `parametrization`,
`parametrization_jacobian`, `step_factors`, `source_factor`. Adding a new wave equation
means adding a subclass with those four, not touching `simulate`. A scheme that needs
several launches per step overrides `Simulation.define_step` instead (the staggered
elastic's stress+update pair does), still without touching `simulate`.

The vector siblings: `elastic.ElasticWave` is staggered (component `c` half a node up
axis `c`, declared via `component_offsets`, which `utils.distribute` honours), carries
`space_order` 2 to 8 at per-axis cost, and is the exact transpose at every order. Its kernels
read `gamma` alone and average it onto each point per read (no inertia or shear grids).
Its walls are not images (a wall reflection turns P into S waves) but the staggered SBP
closures of Prochnow et al. 2017 (`stencils.staggered_pair`, the low wall's rows in the
preamble, mirrored onto the high wall by `node_rows`/`half_rows` of `common.cuh`):
consistent at the wall, a run converges about two orders past their order r, where the
old graded rows stalled. Summation by parts turns the update's `-M^-1 D+^T W` into `D-`
(and back), so the update takes the other derivative's rows and no kernel reads a norm;
the norms live in Python (`point_weights` for the gradient chain, `point_inverse_inertia`
for a point load). The pml memory terms use the same rows, so their adjoint transposes
still pair. Each warp votes (`warp_deep`) on the axes it lies past the band of
(`CLOSURE_BAND`: 2r rows Taylor, 3r-1 optimized, whose `D-` follows from `Q- = B - Q+^T`)
and takes a template path without their wall terms, so a warp at a fast-axis wall runs the
closure along that axis alone; an axis needs `2 closure_band + 3` nodes. A band reads
further than a radius, so the fused step puts each axis' last tile flush with its end
(`tile_origin`) and the blocked step shifts its cores (`origin`) until no tile edge cuts a
band.
`ElasticWave.relaxation` (an `elastic.Relaxation`) is the material's own attenuation: a
generalized Zener body, `-DRELAXATION` memory variables per stress settled in the stress
pass, fitted by `zener` to a constant Q over a band. The relaxed step is its own transpose,
so `sensitivity` and `source_sensitivity` take it; the reversing variants, the fused and
blocked steps and a pml refuse it. `ElasticWave.attenuation` makes the loss a field: a nodal
scale on the Zener weights (`-DATTENUATION`, Q ~ quality / attenuation), the memory then run
at unit weights and the stresses losing the scale times the unit body's correction.
`anisotropic.AnisotropicElasticWave` is the collocated cell assembly: order 2 only (the
gather costs `(2r)**(2*ndim)`), but it takes an arbitrary symmetric Voigt `C`, which the
staggered layout cannot. Both are lossless-reversible with kernel-less Traction/Clamped
boundaries. The staggered scheme's one-step read reach is `2r-1` nodes (`Simulation.reach`),
which sizes the reconstruction strip.

`maxwell.MaxwellWave` is the Yee lattice as `-C^T nu C`, which is the staggered elastic
layout with the normal-stress block deleted, so it shares that whole geometry layer:
`point_average`, `point_harmonic`, `pair_average` and their adjoints are free functions in
`wave.py`, not methods, precisely because two equations need them (`wall_weights` beside
them is Maxwell's alone now, elastic weighing by its closure norms). It is
2D/3D only and its kernel-less walls are `Conductor`/`Magnetic`, both mirror symmetries:
the curl reads past a wall off the field's image and the update off the curl's
(`node_imaged`/`half_imaged`, the parity on `-DCONDUCTOR_FACES`), so the walls keep
the full order and the operator its own transpose; the pml memory terms stay graded. Its class switch
`magnetic` (the `derive_inertia` idiom) adds `-DUSE_MAGNETIC` and the pair-point curl
density; unset, both adjoint kernels carry no stencil at all, since a uniform `mu` leaves
the stiffness with no design dependence.

**Two forward paths skip launches and traffic, bitwise the plain ones.** A 2D float32
pressure run (`simulate` only) takes `PressureWave.define_blocked_step`: tiles stepped
several steps a launch in shared memory, the excitation, the Neumann/Dirichlet refill and
the record inside the tile, launched through `march`'s graphs; only where launches
(`SMALL_BLOCKS`, `SMALL_WAVES` waves of threads) or DRAM (`LARGE_BLOCKS`, fields past `LARGE_L2` times L2, at order 2 also inside it up to `MIDDLE_WAVES`) bound the
plain step, at orders 2 and 4 (6 and 8 on small grids of `SMALL_SMS` multiprocessors), without pml, mask or streaming. Past `LARGE_L2` times L2 with
interior sensors a 2D run marches first (`_define_marched_rows`, `MARCHED_ROWS`: runs of
columns walking axis 0, step k k radii behind). In 3D at order 2 (interior
sensors) the same call returns a marched step (`MARCHED_BLOCK`: columns of tiles walking
axis 0, step k k planes behind) where the fields pass 1.5 times L2. Ghosts are written
back by the tile whose core holds their mirror. The elastic stress and update pair
becomes one `fused_kernel` (stresses of a tile and its ring in shared memory) where the
fields spill out of L2 and the ring at most doubles the tile (2D, and 3D at order 2). A
small 2D elastic grid (`BLOCKED_WAVES`), or an order-2 one past 2.25 times L2
(`LARGE_BLOCKED`), takes `ElasticWave.define_blocked_step`: the stresses and update of
several steps in shared memory. A small 2D `MaxwellWave` grid without pml or `magnetic`
takes `MaxwellWave.define_blocked_step` (`BLOCKED`, `BLOCKED_WAVES` of maxwell.py; past L2
`LARGE_BLOCKED`, at order 4 only past `LARGE_L2` times L2 on `PAST_SMS` multiprocessors) the
same way, the curl in place of the stresses; two sources on one point keep the pair.
Past L2 the Maxwell pair also fuses into one `fused_kernel` (`FUSED_TILE`), as elastic.
`AnisotropicElasticWave.define_blocked_step` blocks the 2D cell gather the same way, on a
wave of tiles (`BLOCKED`) or past twice L2 (`LARGE_BLOCKED`).

**2D Maxwell needs none of that.** Out of plane one component survives and the curl-curl
collapses to a flux divergence, so `maxwell.ElectricWave` (E_z, permittivity as inertia)
and `maxwell.MagneticWave` (H_z, inverse permittivity as stiffness) are `PressureWave` on
the existing `scalar.cu`. Both `examples/tpto/` drivers use them, and both get exact
gradients at any order through the transposed pressure adjoint below.

**`Simulation.domain`** (scalar family only, `accepts_domain`) is a nodal mask of the
physical domain. Each flux cell's radius is capped by the run of domain nodes on either
side, 0 across the wall, so the wall is an exact zero-flux staircase and no tap reads
outside; hence `fd_kernel` launches only tiles holding a domain node (`-DUSE_DOMAIN`,
`domain_cells` / `domain_tiles`), bitwise equal to launching all, and the outside
material is never read. ~2x on the voxelized bunny, little on a disk. The material
gradient kernels are not graded, so `sensitivity` & co. refuse a domain
(`source_sensitivity` accepts it). Trap: at order > 2 the old void approach (low
`gamma` outside) couples the solid to the void's wave field through the wide taps.
`Simulation.dirichlet` is the homogeneous-Dirichlet sibling: held nodes are not stepped
and the cell onto one stays open with the zero at the cell *midpoint* (radius code
`DIRICHLET` = 7), exact method of images at order 2; walls/obstacles compose with
`domain` per node. Masked problems: prefer `space_order = 2`.

**Compile-time configuration is the central idea.** `compile_kernels` builds one
`cp.RawModule` per `(ndim, precision, damping, space_order)` combination: `NDIM`,
`USE_FLOAT`, `USE_DAMPING` and `USE_MAGNETIC` go in as `-D` flags, while two source blocks
are *prepended* so CuPy's module cache keys on them without a flag: the stencil table from
`stencils.preamble(space_order, stencil)` (`Simulation.stencil`, default `"optimized"`, the
dispersion-fitted full-radius row, second order under refinement; `"taylor"` the formal-order one; the graded rows below it stay Taylor and serve only a `domain`'s cut cells and Maxwell's pml memory terms; orders 2 to 8 add the elastic closure tables), then `kernels/common.cuh`.
That prelude holds what every `.cu` repeated (the `real_t` typedef, the `OP_W`/`SG_W`
accessors, `rad_half`, the staggered closure, `PAIR_ROW`, and the four transfer kernels); the `AXIS_*`
macro blocks stay per file, since the anisotropic adjoint's signature genuinely differs. Any new flag is added to both the
`.cu` header block and `Simulation.compile_flags`.

**Closure factories.** `sim.define_step`, `define_boundary`, `define_excitation`,
`define_get_signal`, `define_gradient`, `define_frechet` each build the launch config and a
mutable `args` list once, then return a small closure that patches only the changing pointers
per step. Per-step host work is deliberately near zero — keep it that way when editing the
loops.

**Every time loop goes through `wave.march`.** It captures `CHUNK` (24) steps as one CUDA
graph and replays it, since on driver-sized grids (~256²) the ~5 µs CuPy launch, not the
kernel, is the cost; replay is 2–3x faster there and neutral on large grids. Records the
kernels index by row (`source.signal`, `um`, the strip, the history) go through a `Window`,
staged into fixed buffers per chunk. A `step(t, *records)` must therefore only launch
kernels, pick its slots by `t % 2` / `t % 3` rather than rebinding variables, and touch
records only via its windows. `march` falls back to the plain loop when the staging exceeds
L2 (e.g. the `sensitivity` history on large grids). `tests/wave_test.py` pins replay ==
plain loop bitwise.

`boundary.py` is declarative: `BoundaryCondition` names a kernel string and nothing else, so
`Simulation.boundary` can carry a per-face layout long before compilation; `define_boundary`
groups faces by condition into a bitmask so the default stays one launch.

**`Simulation.pml`** is a convolutional PML (`boundary.Pml`) for every equation, the
absorber to reach for over `sponge`. Memory lives on per-axis slabs only (`slab_node` /
`slab_index` / `SLAB_OR_RETURN` in `common.cuh`) and is added by `pml_*` kernels launched
after each pass of the step; the adjoint steps their transpose (`pml_adjoint_*`), so with a
pml no equation's adjoint is `define_step` any more. A stretched stress or curl carries every
lined axis' memory (the shared scratch for the staggered schemes, one buffer plus a
`layers` table for the anisotropic one), which is what holds the corners. It excludes
`damping` and a `domain` mask; the material gradient is zeroed on `pml_nodes` (`frozen`).

**Multi-GPU** comes two ways. `misfit_gradient(..., devices=[0, 1])` (and `measure`,
`misfit`) deals shots out, one thread and stream per device; a device may repeat
(`devices=[0, 0]`), two shots then sharing it, which pays only while both shots' fields
fit in L2 together. `Simulation.devices` splits
axis 0 (`decomposition.py`): every subdomain is a plain local `Simulation` stepping its
rows plus a wide halo with the unmodified kernels, and `march` calls `exchange(state)` every
`EVERY` steps, so `state` (field slots plus the closures' `memory`) must name everything a
march carries. `simulate`, `sensitivity`, `reconstruction_sensitivity` and `superposition_sensitivity`
carry `@decomposable`; the rest are `@undivided`. The split run is bitwise the whole one.

**The split is not distributed end to end.** The indicator goes in as one global array and
every output (field, gradients, record) comes back assembled: on the calling GPU for a cupy
indicator, in host RAM for a numpy one, which is the only way past one GPU's memory. Host
RAM must therefore hold the indicator plus the returned fields (about 8 B/node forward,
12 B/node superposition in float32, plus about one field during assembly), and everything
runs in one process on one node. Size a run against that, not only against the GPUs,
including on the Ilmenau A100 nodes (4 per node, 8 on makalu88). Per-GPU input and output
pieces, and a multi-node exchange, are not implemented yet; both are needed before a run
spanning nodes (e.g. 12 H200s, where one 4500³ field is about 365 GB).

**The CPU fallback.** `backend.py` picks the array module once, at import: cupy where it
finds a device, else `cpu.py` (numpy, plus `asnumpy`, no-op streams and events, and a
`RawModule`); `CUWAVE_DEVICE=cpu|gpu` overrides. Every module imports `cp`, `cpt`, `ndi`
and `ON_GPU` from `backend`, never cupy. `cpu.RawModule` prepends `kernels/cpu.hpp` (the CUDA
builtins as C++: thread-local `threadIdx`, blocks across OpenMP threads, a block's threads
in turn, a warp of one thread, `atomicAdd` an omp atomic) and compiles the unchanged `.cu`
with `CXX` and `CUWAVE_CXXFLAGS`, cached in `~/.cache/cuwave`. Shared memory and block
barriers do not compile there, so every fast path (blocked, fused, streamed, marched,
folded refill, graphs, the side stream) declines on `not ON_GPU` and `devices` raises.

### Adjoint sensitivities (`sensitivity.py` + `kernels/<equation>_sensitivity.cu`)

Four variants, identical signature and return (the spectral one adds `frequencies` and an
optional `region`), differing only in how the forward field is made available to the
backward pass:

| | memory | `sim.damping` | gradient |
|---|---|---|---|
| `sensitivity` | stores all `N + 2` fields | supported | exact transpose of the discretization |
| `reconstruction_sensitivity` | 7 grids and `N + 2` copies of the strip, or `checkpoints + 1` snapshots | supported: weak damping is run backwards, strong damping is what the strip pays for | the same transpose, wherever the strip shields it |
| `superposition_sensitivity` | 5 grids, independent of `N` | rejected (`require_lossless`) | consistent, not exact; `scale` (k) trades a k² bias against round-off |
| `spectral_sensitivity` | 8 grids, independent of `N`, plus a running DFT on `region` | supported | exact once both runs decay; spectral costs only (`intensity`) |

Both reconstructing variants rebuild the forward field rather than storing it, which is why
`superposition_sensitivity` needs a **lossless operator** and rejects `damping` outright.
Each reports its own health: `info["drift"]` and `info["strip"]` for the strip variant,
`info["cancellation"]` for the superposition one, which past `CANCELLATION_LIMIT` means the
gradient is mostly round-off and the caller must raise `scale`. See `docs/sensitivity.md`.
A pml counts as irreversible: `superposition_sensitivity` refuses it, `reconstruction_nodes`
puts it behind the strip (dilated in every direction, diagonals included), and
`spectral_sensitivity` restarts the adjoint memories per frequency.
`reconstruction_sensitivity(..., strip_dtype=)` stores the strip as float32 or bfloat16
(a `uint16` record that `Window(dtype=)` widens on staging), trading exactness for memory.
Its reverse step runs on a side stream beside the next adjoint step, the two meeting only
in the gradient, bitwise the serial order; off once `U`, `P` and the gradients exceed L2.
A damped node is irreversible only past `REVERSIBLE_GROWTH` (`reversible_damping`): the
reverse march is `fd_step` with the damping negated, so physical attenuation needs no strip.
`checkpoints=c` cuts the run into segments whose strip costs about one snapshot (fields plus
the step closure's `memory`, the pml aux buffers every pml factory exposes) and reverses
them in the treeverse order of `checkpoint_schedule`: memory independent of `N`, at the cost
of replaying (`info["sweeps"]`).

`spectral_sensitivity` (adapted from fdtdx and the Meep adjoint) needs no history at all: the
cost's derivative is fitted by sinusoids at `frequencies` (raises if it is not spectral), the
adjoint is a **causal** run driven by a pulse with the same DTFT at each frequency, and the
gradient is `gradient_step` on the complex DFTs (`define_dft`, triplet `z^-2, z^-1, 1`). It
is exact only once both runs have decayed: a constant tail is continued in closed form
(`settled`), and `info["decay"]` (warn past `DECAY_LIMIT`) is the oscillating rest. The DFT
must cover ghost nodes too, since the stiffness gradient reads them at the walls.

`sensitivity` and `reconstruction_sensitivity` are exact at any order. Above order 2 the
pressure operator is not its own transpose (wide flux under a varying stiffness), so
`PressureWave.define_adjoint_step` steps lambda with `adjoint_kernel`, `W^-1 A^T W` written
as a gather; near a wall it reads lambda, u and the stiffness through the same mirror as
the step, which is the whole wall path of the adjoint and gradient kernels. Those three kernels launch on `split_grid_block`: the near-wall columns of the
fast axis are packed into leading blocks, so only those blocks and the near-wall rows run
the general wall path (a warp holding one wall node would otherwise run it for all 32
lanes). Masked runs (`domain`/`dirichlet`) are not covered: material gradients refuse them
and `source_sensitivity` falls back to `define_step`, exact at order 2 only.

**`Simulation.gradients`** names further fields to differentiate (`GRADIENTS`: `"damping"` on
every equation, `"attenuation"` on a relaxed `ElasticWave`). Each name adds
`-D<NAME>_GRADIENT` and one accumulator, returned under the same key; `misfit_gradient` and
`response_gradient` then return a dict, `"indicator"` beside those fields. Unnamed, every
kernel compiles as before (bitwise, same speed, same memory); named, it costs one more
read-modify-write of a grid per adjoint step. The damping density is the first time
difference where the inertia takes the second (`damping_gradient_args`, `1 / (2 dt)`), the
attenuation one the relaxation's correction paired with the forward strains in the stress pass.

All three return gradients with respect to `(mass, stiff)` over the padded grid. Converting
to a gradient with respect to the design indicator is the caller's chain rule via
`sim.parametrization_jacobian(indicator)` — `utils.misfit_gradient` is the reference for
how. `source_sensitivity` is the odd one out: it differentiates the same cost with respect
to `source.signal` rather than the material, in four grids and no history.

### Optimization layer

- `optimization.py` — `Adam` and `Lbfgs` (two-loop recursion plus Armijo `search`, which
  takes a forward-only `f(design) -> cost` and an optional `project`). Plain CuPy arrays, no
  framework.
- `regularization.py` — every `Regularization` is a map (`__call__`) carrying its own
  adjoint (`grad`), so they compose like the forward/adjoint pair. **The driver is the only
  place the composition order exists**; each class knows only its own adjoint.
- `nn.py` — torch `Generator` reparametrizing the design field (autograd handles its own
  gradient; only the field-to-cost step is hand-adjointed).
- `utils.py` — the application glue: `distribute`/`point_source`/`shots`/`Sensors`
  (multilinear interpolation onto the grid and its transpose), `interior_slice`/`threshold`,
  the fwi pair `misfit`/`misfit_gradient` and the tato pair `response`/`response_gradient`,
  both routing the chain rule through the private `_reparametrize`. Objectives live here
  too: `energy` (a time integral, tato) and `intensity` (a running DFT, tpto). An objective
  sees the whole `(N, num_sensors)` record, so a spectral figure of merit needs no new
  machinery.
- `evals.py`, `geometry.py`, `signals.py` — scoring, region masks, source wavelets.
  For Maxwell use `ricker`, not `sineburst`: the curl-curl null space is driven by the
  divergence of the source, and only a wavelet with zero mean *and* zero first moment
  leaves no static blob behind.
- `postprocessing.py` — the shared field-figure helpers, in node-index coordinates.

### Drivers (`examples/`)

Flat top-to-bottom scripts, not functions: an ALL-CAPS settings block, then setup →
measurement → optimization → evaluation → postprocessing, separated by 87-character banners.
`matplotlib` reaches a driver through `cuwave.postprocessing`.
`examples/forward/scalarND.py` is the minimal driver and `examples/fwi/scalar2D_fwi_adam.py`
the full one; copy their shape. `examples/tpto/` holds the photonic inverse-design
driver (a metalens), which is `examples/tato/`'s shape with `intensity` in place of
`energy` and a sponge plus `spectral_sensitivity` on the design region.
`examples/validation/` cross-checks the Maxwell classes against fdtdx: one script runs in a
separate jax venv and writes `tests/reference/*.npz`, which `FdtdxReferenceTest` replays.

`site/` is the browser demo published to GitHub Pages by `.github/workflows/pages.yml`:
`build.sh` concatenates what `cpu.RawModule` compiles (`cpu.hpp`, the stencil table,
`common.cuh`, `scalar.cu`, order 4 by default) and compiles it with `solver.cpp` to
WebAssembly twice, `solver.js` and `solver-threads.js` (a pool splitting `fd_kernel`'s
blocks; it needs cross-origin isolation, which `coi.js` supplies through a service worker
where the host sends no headers), so the page steps the unchanged `fd_kernel`. Each face
is a margin off the domain (Neumann), behind `dirichlet` nodes (Dirichlet) or a sponge
(absorbing). `solver.cpp` ports `domain_cells`, `domain_tiles`, `sponge`,
`excitation_weights` and `simulate`'s step order by hand; a change to any of them, or to
`fd_kernel`'s arguments, must be mirrored there, and `tests/web_test.py` (bitwise on the
CPU backend, one and four threads, orders 2 and 4) catches a mismatch. `gpu.js` is a WGSL
port of the same step, used where the browser offers WebGPU unless the address ends in
`?cpu` (`?gpu` shows why it fell back); no test covers it (no WebGPU in CI), so a
change to `fd_kernel` must be mirrored there by hand too.

### Docs (`docs/`)

An Obsidian wiki (one page per module, indexed by `docs/Home.md`) carrying the *what and
why* — governing equations, symbol-to-identifier bindings, design trade-offs. Adding a module
page and its `Home.md` line is one edit. The `.cu` files have no docstrings by design, so
the `docs/cuda_*.md` pages are the only ones that document arguments.

## Traps

- **`damping` is an absorber, not a material loss.** It decays every frequency at the same
  rate in time, so its Q grows with frequency; an elastic material's attenuation is
  `ElasticWave.relaxation`. In Maxwell the same term is ohmic conductivity, which is physical.
- **A pml on a vector equation needs `frequency` > 0** (the CFS shift): unshifted, a static
  mode grows (elastic) or never decays (Maxwell). Elastic lined faces must be `Clamped`
  (a traction wall behind the layer grows a surface wave), and `AnisotropicElasticWave`
  refuses a `C` with a backward wave along a lined axis (`backward_axes`, Becache 2003).

- **A GPU-only path gates on `ON_GPU`.** Anything reading `cp.cuda.Device().attributes`,
  launching with `shared_mem`, capturing a graph or using `__shared__`/`__syncthreads` has
  no CPU counterpart: `cpu.py` defines no `Device`, so a missed gate fails loudly there.
  `cp.asnumpy(x)`, not `x.get()`, which numpy arrays lack.
- **dtype is unchecked all the way to the kernel.** `cp.RawModule` takes raw pointers, so a
  float64 `Source.signal` in a float32 sim is read as garbage and only NaNs a few hundred
  steps later. Pin `dtype=sim.dtype` on every array handed to a kernel; note
  `float32_array / np.float64_scalar` promotes.
- **Drivers use nondimensional units** (L = c0 = rho0 = 1). SI-scale fields in float32 give
  gradients ~1e-20, whose square underflows Adam's second moment to zero and yields NaN.
- **The blocked and fused steps are bitwise the plain kernels only through pinned
  rounding.** nvcc contracts `a*b + c*d` into an fma either way round, differently per
  kernel and per order, so `flux_divergence_means` and the blocked update spell the float32
  rounding out with `MUL_RN`/`FMA_RN` (`common.cuh`) as `fd_kernel` compiles it. A change to
  `fd_kernel`'s update, the flux or the damping term must be mirrored there; `BlockedTest`
  and `FusedTest` catch a mismatch.
- **Every timing brackets `cp.cuda.Stream.null.synchronize()` on both sides** — launches are
  asynchronous, so a bare `time.time()` pair measures the launch, not the kernel.

