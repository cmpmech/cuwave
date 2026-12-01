# Wave
a wave simulation is set up as follows:
1. define wave equation (& parametrization) with a `Simulation` subclass
	- `PressureWave`, with `ScalarWave` and `AcousticWave`, and the 2D Maxwell reductions `ElectricWave` and `MagneticWave`
	- `ElasticWave`
	- `AnisotropicElasticWave`
	- `MaxwellWave`, with `DielectricWave`
2. define source with `Source`
3. define `indicator` (if heterogeneous)
4. define postprocessing (which signals to save)
5. run simulation with `simulate`
## simulate
`simulate` has two jobs:
1. preparation of the kernels
	- `fd_step` (spatial discretization)
	- `bc_step` (modification for boundary conditions)
	- `excitation_step` (source contribution)
2. unrolling of the time integration (where kernels are executed at each time step), handed to `march`, the launches of a blocked step included where `define_blocked_step` returns one and the second pair of fields it writes into fits in memory

- the `Simulation`class (and its derived versions) collect the simulation setup
- the `define_[kernel]` prepare the specific kernels
## Simulation
`Simulation` is the base dataclass holding the **discretization** & **implementation** settings

From those it derives everything the kernels are launched and compiled with: so a `Simulation` is built once per setup and then passed around read-only

| member         | signature         | description                                                                                                                                                 |
| -------------- | ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| derived layout | `__post_init__()` | resolves the dimension `ndim`, the padded shape `Nx_padded`, the C-contiguous `strides` and the `dtype`, and rejects a `space_order` that is odd or below 2 and an unknown `stencil` |
| stencil | `stencil="optimized"` | the full-radius coefficient row the kernels compile against: the dispersion-fitted one of [stencils](stencils.md) by default, `"taylor"` for the formal-order one |
| kernel options | `compile_flags`   | extra `nvcc -D` flags, empty here and extended by the derived classes                                                                                       |
| step | `define_step(kernels, mat)` | the step closure, one `fd_kernel` launch here; a scheme needing several launches per step overrides it, which is how the staggered [elastic](elastic.md) exists without touching `simulate` |
| blocked step | `define_blocked_step(mat, source, sensors)` | a `Blocked` closure advancing several steps a launch, the excitation, the ghost refill and the record inside it: `None` here, and overridden by [scalar](scalar.md) `PressureWave` and [elastic](elastic.md) `ElasticWave` |
| folded step | `define_folded_step(kernels, mat, source)` | the step, the excitation of `source` and the ghost refill in fewer launches, `step(u0, u1, u2, signal, t)`, which `simulate` takes in place of the three: `None` here, and overridden by [scalar](scalar.md) `PressureWave` |
| adjoint step | `define_adjoint_step(kernels, sens_kernels, mat)` | the closure stepping the adjoint field by the transpose of the step's operator under the cell weights: `define_step` itself here, for an operator that is its own transpose, and overridden by [scalar](scalar.md) `PressureWave`, whose operator is not above order 2 |
| staggering | `component_offsets` | `(ncomp, ndim)` grid offsets of each component, `None` for a nodal unknown; what [distribute](utils.md) shifts by |
| domain | `domain` | a nodal mask of the physical domain, `None` for the whole box: its tiles alone are stepped and its wall is a zero-flux staircase, see [scalar](scalar.md), the one family that takes it |
| held nodes | `dirichlet` | a nodal mask held at zero and never stepped, the cells onto it left open onto a zero at their midpoint: a homogeneous Dirichlet wall or obstacle, anywhere in the box |
| devices | `devices=None` | the GPUs axis 0 is split over, which every function taking the `Simulation` then runs on, see [decomposition](decomposition.md); `None` for the current device alone |
| further gradients | `gradients=()` | the fields of `GRADIENTS` (`"damping"`, `"attenuation"`) the [sensitivity](sensitivity.md#further-fields) variants differentiate besides the material, each one a field the simulation sets, and `damping_gradient_args(grads)` the accumulator and scale a closure appends for the first |
| strip radius | `reach` | nodes one step reads past a point, `space_order // 2` here; what sizes the [reconstruction](sensitivity.md) strip |
| measured timestep | `stable_timestep(sim, indicator, iterations=60, safety=0.95)` | the largest stable step, power-iterated on the step kernel rather than estimated from the speed and the spacing as `stable_dt` is |

A specialization adds the physics: it turns one design field `indicator` $\gamma$ into the nodal coefficient fields the kernels read, and supplies the constants that fold $\Delta t$, $\Delta x$ and the material scaling into the update

| member             | signature                                  | description                                                                                                                                                    |
| ------------------ | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| materials          | `build_materials(indicator)` | evaluates the parametrization on $\gamma$ and returns the nodal fields the kernels read, `damping` among them, mirroring their ghost ring into the value the reflecting wall implies |
| coefficients       | `parametrization(indicator)`               | maps $\gamma$ onto the coefficient fields, returning `None` for the one the kernel derives                                                                     |
| derivative         | `parametrization_jacobian(indicator)`               | the pair $\left(\partial m/\partial\gamma,\,\partial k/\partial\gamma\right)$ the [sensitivity](sensitivity.md) analysis contracts the adjoint with            |
| per-axis factors   | `step_factors()`                           | the constant multiplying the flux difference along each axis                                                                                                   |
| source scaling     | `source_factor()`                          | the constant the excitation carries on top of $\Delta t^2/m$                                                                                                   |
| kernel arguments   | `step_kernel_args(mat)`                    | packs the material fields into the argument tuple of the step kernel                                                                                           |
| excitation weights | `excitation_weights(mat, lin_index)`       | evaluates $\Delta t^2/m$ at the source nodes only, so a derived inertia field is never formed over the whole grid, carrying the damped update's divisor $1/\left(1+\beta\right)$ with $\beta=d\,\Delta t/2m$ so the injected impulse does not depend on $d$                                              |
| kernel options     | `compile_flags`                            | adds `-DUSE_DAMPING` once `damping` is set, and `-D<NAME>_GRADIENT` per name of `gradients`                                                                                          |
## wave equations
Each equation family lives in its own module and fills the hooks above, so adding one means adding a subclass, not touching `simulate`

| family | module | unknown | what it buys |
|---|---|---|---|
| `PressureWave` with `ScalarWave` and `AcousticWave` | [scalar](scalar.md) | one per node | the cheapest operator, any even `space_order`, and the two-phase interpolation the [tato](tato.md) driver optimizes over |
| `ElasticWave` | [elastic](elastic.md) | `ndim` per node, staggered | the vector equation at a cost linear in the stencil radius, and the exact transpose at every order |
| `AnisotropicElasticWave` | [anisotropic](anisotropic.md) | `ndim` per node, collocated | an arbitrary symmetric Voigt $\mathbf{C}$, at order 2 only |
| `MaxwellWave` with `DielectricWave` | [maxwell](maxwell.md) | `ndim` per node, staggered | the curl-curl equation on the Yee lattice, which is the elastic layout with the normal-stress block deleted |
| `PolarizedWave` with `ElectricWave` and `MagneticWave` | [maxwell](maxwell.md) | one per node | the 2D out-of-plane reductions, which are `PressureWave` with its two coefficient fields exchanged |

## define_\[kernel]
Every kernel launch in the time loop is prepared by a `define_[kernel]` factory: it is called **once** during setup and returns a closure that launches one compiled kernel

Everything that does not change between time steps is resolved at that point: the launch configuration, the flat index arrays, the material and geometry arguments, and the scalar casts

```python
args = [None, None, None, *sim.step_kernel_args(mat), *axis_geometry(...)]

def fd_step(u0, u1, u2):
    args[0], args[1], args[2] = u0, u1, u2
    fd_kernel(grid, block, args)
    return u2
```

### kernels

| factory              | module           | kernel              | closure                                          |
| -------------------- | ---------------- | ------------------- | ------------------------------------------------ |
| `sim.define_step`    | `wave.py`        | `fd_kernel`         | `fd_step(u0, u1, u2)`                            |
| `define_boundary`    | `boundary.py`    | one per condition   | `bc_step(u)`                                     |
| `define_excitation`  | `wave.py`        | `excitation_kernel` | `excitation_step(u, signal, t_index)`            |
| `define_get_signal`  | `wave.py`        | `get_signal_kernel` | `get_signal_step(u, um, t_index)`                |
| `define_set_signal`  | `wave.py`        | `set_signal_kernel` | `set_signal_step(u, um, t_index)`                |
| `define_dft`         | `wave.py`        | `dft_kernel`        | `dft_step(u, table, t_index)`                    |
| `define_gradient`    | `sensitivity.py` | `gradient_kernel`   | `gradient_step(g_mass, g_stiff, u0, u1, u2, l1)` |
| `sim.define_adjoint_step` | `scalar.py` | `adjoint_kernel` | `adjoint_step(l0, l1, l2)` |
| `define_adjoint_gradient` | `scalar.py` | `adjoint_gradient_kernel` | `adjoint_gradient_step(l0, l1, u1)` |
| `define_adjoint_gradient` | `elastic.py`, `maxwell.py` | the step pair, or `fused_kernel`, under `-DGRADIENT` | `adjoint_gradient_step(l0, l1, u1)` |
| `define_adjoint_excitation` | `wave.py` | `adjoint_excitation_kernel` | `adjoint_excitation_step(l2, signal, u1, t_index)` |
| `define_superposed` | `scalar.py` | `superposed_kernel` | `superposed_step(u0, u1, u2, mass=True)` |

Conventions shared by all of them

| convention | reason |
|---|---|
| prebuilt `args` list, field slots overwritten per call | one allocation instead of $N$, see above |
| scalars pre-cast to `np.int32` / `sim.dtype` | `RawKernel` marshals by the object's own type, so an untyped Python scalar is rejected outright and a mismatched array dtype is read as garbage |
| grid indices flattened on the host by `flatten_indices` | the padded strides are known at setup, so the device never recomputes them |
| axis extents and strides packed by `axis_geometry` | one ordering of the trailing kernel arguments for every `ndim`, with or without the per-axis factors, mirrored by hand only in `boundary.py`, which `wave.py` imports |
| the closure returns the field it wrote | lets the loop read as `u0 = fd_step(u0, u1, u0)` |
### define_step
Launches `fd_kernel` over the whole padded grid with `grid_block`, one thread per node
### define_excitation
Flat 1D launch of 256 threads, one thread per source, adding the current signal sample into the field. It and the two below are one private factory, `_define_transfer`, differing only in the kernel name and the source weights
### define_get_signal
The mirror image of the excitation, one thread per sensor, writing row `t_index` of the recording

`simulate` calls it after the buffer swap, so the recorded row is the field that was just computed
### define_set_signal
The inverse of `define_get_signal`, one thread per node, writing the field back from row `t_index` of a record

Only the reverse march of the [sensitivity](sensitivity.md) analysis needs it, to replay a recorded boundary strip, which is why it assigns where the excitation adds
### define_dft
The running twin of `define_get_signal`, one thread per node: it adds the field at `position`, times row `t_index` of an $(N,\,\textrm{rows})$ phase table, into an accumulator the caller zeroes, so a discrete Fourier transform builds up during the run and stays inside the captured graph

`spectral_sensitivity` keeps one over the design region in place of a history, its table carrying $\cos\omega t$ and $-\sin\omega t$ per frequency
### define_boundary
see [boundary](boundary.md)
## march
**`march`** runs every time loop in the package, `simulate` and the four [sensitivity](sensitivity.md) variants alike: it calls `step(t, *records)` for `t` in `range(N)`, but captures `CHUNK` steps once as a CUDA graph and replays it

| member | signature | description |
|---|---|---|
| time loop | `march(N, step, windows=())` | runs the `N` steps, replaying the captured chunk where the staging fits and looping plainly where it does not |
| record | `Window(record, halo=0, load=True, store=False, dtype=None)` | a record `step` touches at rows `t .. t + halo`: an input loads those rows per chunk, an output stores them back, and one that does both (the `sensitivity` history) loads only its `halo`. A `dtype` other than the record's is what the kernels read, the record being stored narrower |
| storage | `narrow(values, dtype)`, `widen(values, dtype)` | the conversions a narrowed window stages through, with `BFLOAT16`, a `uint16` record holding the upper half of each `float32`, rounded to nearest even |
| chunk | `CHUNK = 24` | steps per graph, a multiple of every slot rotation period (2 for a pair, 3 for a triplet) |
| blocked launches | `blocked_launches(steps, launches, block, shared, args, slots)` | the `Blocked` closure an equation's blocked step returns: its kernels over the swapped pairs, the per-call values put at `LaunchSlots` |
| blocked tiles | `tile_counts(Nx, tile, halo, origin=(1, 1))`, `covering_hits(...)`, `owner_hits(...)`, `tile_lists(...)` | tiles whose cores cover the interior from `origin`, the tiles holding each source (halo included) or recording each sensor (core), and their per-tile CSR lists; an [elastic](elastic.md) step moves `origin` before node 1 so no tile edge cuts a wall's closure band |

A graph holds fixed pointers and fixed scalars, so a captured step cannot move along a record. The windows therefore stage each record through a buffer of `CHUNK + halo` rows, copied in before and out after each replay, and `step` addresses that buffer at row `k` where the plain loop addresses the record at row `t`. That fixes what a `step` may do: launch kernels only, pick its slots by `t` modulo a divisor of `CHUNK` (never by rebinding a variable, which a replay would not repeat), and touch each record only through its window. A record the kernels index by row offset has to be contiguous, so a backward pass that reads one in reverse hands over a reversed copy, while the history, whose rows go to the kernels as separate pointers, can be a reversed view

The price is the staging copy, which is free while the buffers sit in L2 and is otherwise a pass over every buffered field. `march` therefore replays only while the staging fits in the device's L2 and falls back to the plain loop past that, which is also where a kernel outlasts its launch and the graph would save nothing

A narrowed window is staged either way, since the kernels cannot read its record: past L2 its chunks are converted and stepped plainly. cupy has no bfloat16 type, so `BFLOAT16` is carried as raw bits, which keeps the `float32` exponent range a `float16` record would underflow on nondimensional amplitudes; the narrowed strip of `reconstruction_sensitivity` is what uses it
### define_gradient
see [sensitivity](sensitivity.md)

## the staggered lattice

A staggered equation puts its unknowns off the nodes, and the geometry that follows is a
function of `component_offsets` and `PAIRS` alone rather than of the physics, so it lives
here and both [elastic](elastic.md) and [maxwell](maxwell.md) call it

| member | signature | description |
|---|---|---|
| voigt order | `PAIRS` | the $\left(k,l\right)$ pairs per dimension, the shear or curl rows being `PAIRS[ndim][ndim:]` |
| weights | `wall_weights(sim, axes)` | the cell weights $W$ of a point family staggered along `axes` (`(c,)` for component `c`, the pair for a pair point), halved on the walls of the other axes, which [maxwell](maxwell.md) weighs its points by; [elastic](elastic.md) takes its closure's norms instead |
| averages | `point_average(sim, field, c)`, `point_harmonic(sim, field, c)`, `pair_average(sim, field, axes)` | the arithmetic and the harmonic two-node mean at a component point (an elastic density, a permittivity) and the harmonic four-node mean at a pair point |
| average adjoints | `point_average_adjoint(sim, density, c)`, `point_harmonic_adjoint(sim, density, field, c)`, `pair_average_adjoint(sim, density, field, axes)` | their transposes, which is how a point density is chained back onto the nodal design field |

They are free functions taking `sim` rather than a shared base class: what the two
equations hold in common is the lattice, and their material models, `build_materials` and
`define_step` are precisely what they do not share

## the CUDA prelude

`compile_kernels` prepends two source blocks to every `.cu` before handing it to
`RawModule`: the coefficient tables from [stencils](stencils.md) `preamble`, then
`kernels/common.cuh`. The prelude carries what every equation repeats, so a `.cu` holds
only its own operator: the `real_t` typedef with its rounded `MUL_RN` and `FMA_RN` (which nvcc never contracts, so two kernels inlining one formula round alike), the `OP_W` and `SG_W` accessors and the mirrored taps of the pressure walls
with their `__constant__ tables`, `NPAIRS` / `PAIR_ROW`, `rad_half`,
the staggered SBP closure of the elastic walls, `clamped_face`, and the byte-identical `excitation_kernel`, `get_signal_kernel` and
`set_signal_kernel`

Injecting it as source rather than as an include keeps the module cache correct without an
include path, exactly as the stencil table already did. What stays per equation is the
`AXIS_*` and `INTERIOR_OR_RETURN` macro block, which is **not** common: the anisotropic
adjoint takes no per-axis factors where the others do, so one shared definition would
change its kernel signatures rather than deduplicate them
