# CUDA maxwell

The forward kernels of the vector curl-curl [maxwell](maxwell.md) equation: one pass forming the curl on its staggered pair points, one pass gathering the transposed curl into the update. Compiled with `GRADIENT`, the same passes step the adjoint and add its gradient densities on the way. The 2D reductions run on [cuda_scalar](cuda_scalar.md) instead and reach none of this

## compilation logic

| flag | set from | effect |
|---|---|---|
| `NDIM` | `len(Nx)` | selects the interior guard and the geometry macros; 1 is an `#error` |
| `USE_DAMPING` | `damping is not None` | adds the damped update and its two extra arguments |
| `CONDUCTOR_FACES` | `MaxwellWave.compile_flags`, always | the `Conductor` faces as bit $2d+\textrm{side}$, across which the tangential field's image is odd and the curl's even; every other face is `Magnetic`, the parities swapped |
| `USE_MAGNETIC` | `magnetic` | the pair coefficient arrives as a field rather than a scalar |
| `TILE0`, `TILE1`, `TILE2` | `FUSED_TILE`, by `MaxwellWave._define_pair` past L2 without a pml, where the ring at most doubles the tile | compiles `fused_kernel`: the tile a block updates |
| `STEPS`, `TILE0`, `TILE1`, `ROWS` | `BLOCKED` or `LARGE_BLOCKED`, by `MaxwellWave.define_blocked_step` in 2D without a pml or `magnetic`, on a small grid or past it (order 4 only past `LARGE_L2` times L2, on a GPU of `PAST_SMS` multiprocessors) | compiles `blocked_kernel`: the steps a launch advances, the tile and the thread rows sharing it |
| `GRADIENT` | `MaxwellWave.define_adjoint_gradient`, without a pml | `fd_kernel` and `fused_kernel` add the inertia density of the adjoint `u1` against the forward `v1`, and with `USE_MAGNETIC` `curl_kernel` and `fused_kernel` the permeability density, their accumulators appended to the arguments (`MASS_GRADIENT`, `CURL_GRADIENT`) |
| `DAMPING_GRADIENT` | `"damping" in gradients` | under `GRADIENT`, `fd_kernel` and `fused_kernel` add the conductivity density too, `g_damp` and `md` appended to `MASS_GRADIENT` |

`real_t`, `STENCIL_RADIUS`, `SG_W`, `NPAIRS`, `PAIR_ROW`, `rad_half` and the transfer kernels all come from the prelude; see [cuda_elastic](cuda_elastic.md), which documents them. So do the images `node_imaged` and `half_imaged`: a field read past a wall off its reflection about the wall node (a node-centred field) or about the wall itself (a half-point one), with the sign of its parity across the face, so every difference takes the full radius up to the wall. `staged_taps` gathers a difference's $2R$ taps into registers first, read in place where they all lie on stored points and through the images otherwise, so the arithmetic after it is one expression and a warp holding no wall node runs no image code

A pair index `p` is `PAIR_ROW(k, l) - NDIM`, so the curl scratch holds `NPAIRS` fields back to back in the same order the elastic shear stresses use

## device functions

### curl_component
**aim**
the $\left(k,l\right)$ curl component at its own staggered point
**input args**
`u`: an electric field, `NDIM` components of `cs` entries back to back; `idx`, `A`, `S`, `NN`, `F`: geometry, `F` holding $1/\Delta x_d$; `k`, `l`: the pair axes, `k < l`
**how?**
- both taps are half-point differences of a component tangential to the walls of the axis they run along, at the full radius, a tap past a wall read off its image (`node_imaged`): odd across a `Conductor` face, whose wall node holds it at zero, even across a `Magnetic` one
$$b_{kl}=\frac{1}{\Delta x_k}\sum_{j=1}^{R}c_j\left(\tilde u_l^{a+j}-\tilde u_l^{a+1-j}\right)-\frac{1}{\Delta x_l}\sum_{j=1}^{R}c_j\left(\tilde u_k^{a+j}-\tilde u_k^{a+1-j}\right)$$
- byte-identical to `shear_strain` in [cuda_elastic](cuda_elastic.md) but for the sign of the first sum, which is the whole difference between a symmetric gradient and a curl

### pair_weight
**aim**
the cell weight $w_p$ of a pair point
**input args**
`k`, `l`: the pair axes; `A`, `NN`: geometry
**how?**
- a pair point spans a full cell in its own two axes and half a cell on a wall of any other, so the weight is $\tfrac{1}{2}$ per remaining axis the point sits on a wall of: identically 1 in 2D, and $\tfrac{1}{2}$ or 1 in 3D
- computed rather than stored, since it carries no design dependence; under `USE_MAGNETIC` it is folded into `nu_pair` on the host instead

## pml helpers
The layout of [cuda_elastic](cuda_elastic.md) with the normal block deleted: `aux` holds the curl memories $\psi_k$ of the signed $\partial_eE_k$ at the pair point $\left(k,e\right)$, then the force memories $\zeta_c$ of the axis-$e$ part of the force on $E_c$. Every pair point sits half a node up `e`, so the curl memories read the half-point profile and the force memories the node one
### curl_row, Curl
**aim**
`curl_row(c, e)`: the curl row of the pair $\left(c,e\right)$, counted from the first pair; `Curl`: that row `j` nodes along `e` from a node, what the force on $c$ reads along `e`
### curl_term
**aim**
the signed $\partial_eE_k$ at the pair point $\left(k,e\right)$, as `curl_component` takes it: negated when $k<e$, zero for $k=e$ and where the pair point does not exist
**input args**
`u`: any accessor of `(k, j)`, a `Field` forwards and a `Memory` in the adjoint; `k`, `e`: component and axis; `A`, `NN`: node indices and extents; `fe`: $1/\Delta x_e$
### divergence_term
**aim**
the axis-$e$ part of the force on $E_c$, as `fd_kernel` takes it, signed $+$ when $e<c$, with the taps of the pair point each reads
**input args**
`h`: any accessor of `(c, j)`, a `Curl` forwards and a `Memory<Curl>` in the adjoint; `c`, `e`, `A`, `NN`, `fe`: as `curl_term`
### add_curl
**aim**
add $\nu$ times the curl terms `t` of axis `e` onto the pair points, with `pair_weight` or, under `USE_MAGNETIC`, `nu_pair`, as `curl_kernel` weights them

### curl_force
the force `fd_kernel` forms on component `c`, the curl rows of the pairs it belongs to differenced along the partner axis, read `hs` a row and `S` an axis from `idx`, so the update reads the global scratch and `blocked_kernel` its tile through the same code; a pair point past a wall is read off its image (`half_imaged`), whose parity is the opposite of the tangential field's

## kernels

### curl_kernel
**parallelization**
one thread per grid point, writing every pair point it carries
**input args**
`u1`: the field at $t-1$; `nu_pair`: `NPAIRS` fields of $w_p\nu_p$, the harmonic pair means, with `USE_MAGNETIC` only; `nu`: the scalar $1/\mu$, used when the permeability is uniform; `cs`: component stride; `f0..f2`: $1/\Delta x_d$; `N0..N2`, `s0, s1`: geometry; with `GRADIENT` and `USE_MAGNETIC`, `v1`: the forward field `u1` pairs with
**output args**
`h`: `NPAIRS` fields of $w_p\nu b_p$, assigned rather than accumulated; a pair point neither axis carries an unknown for is skipped and keeps the zero the scratch was allocated with, which the gather relies on; with `GRADIENT` and `USE_MAGNETIC`, `g_nu`: the permeability density, accumulated with `-=`
**how?**
- one multiply on the curl of each pair point
$$h_p=w_p\,\nu\,b_p$$
- under `GRADIENT` with `USE_MAGNETIC`, the adjoint curl already formed against the forward one, as `gradient_kernel` pairs them
$$g_{\nu,p}\mathrel{-}=b_p\left(\lambda\right)b_p\left(u\right)$$
- the guard `A[k] > NN[k] - 3 || A[l] > NN[l] - 3` is the pair-point existence test, one staggered ghost per axis of the pair

### fd_kernel
**parallelization**
one thread per grid point, updating every component whose unknown it carries
**input args**
`u0`, `u1`: the fields at $t-2$ and $t-1$; `h`: the weighted curl `curl_kernel` just wrote; `minv`: `NDIM` fields of $1/\left(W_c\bar{\varepsilon}_c\right)$, one per component at its own points, the volume deliberately left out since the force below leaves it out too; `damping`: nodal $\sigma$, with `USE_DAMPING` only; `dt`: $\Delta t$, with `USE_DAMPING` only; `cs`: as above; `f0..f2`: $\Delta t^2/\Delta x_d$; under `GRADIENT`, `v1`: the forward field `u1` pairs with, and `mf`: $1/\Delta t^2$, then under `DAMPING_GRADIENT` `md`: $1/(2\Delta t)$
**output args**
`u2`: the field at $t$, same layout as `u1`, which the adjoint passes as `u0` again; under `GRADIENT`, `g_mass`: the inertia density, accumulated with `-=`; under `DAMPING_GRADIENT`, `g_damp`: the conductivity density on the node, `v1` against the first difference of the adjoint summed over the components in a register (`first`) and written once
**internal args**
`sgn`: $+1$ where the partner axis is below `c` and $-1$ above it; `odd`: the faces of the partner axis across which the curl is odd, the `Magnetic` ones
**how?**
- component $c$ enters the pair $\left(k,l\right)$ as $+\partial_kE_l$ when $c=l$ and as $-\partial_lE_k$ when $c=k$, which is the whole of `sgn`, and the transpose is then the elastic shear gather unchanged
$$f_c=\sum_{m\ne c}\pm\frac{1}{\Delta x_m}\sum_{j=1}^{R}c_j\left(\tilde h_{cm}^{i+j-1}-\tilde h_{cm}^{i-j}\right)$$
- the images make the gather the exact transpose of the curl: a tap past the wall stands for a pair point that read the tangential field's image, and the curl's parity is the opposite of that field's, so the signs agree. On a `Magnetic` wall node, whose unknown is free and owns half a cell, the gather along the wall normal sees each pair point twice, once through its image, so that axis' part is halved
- the march is the three-term recursion of [cuda_scalar](cuda_scalar.md), component by component, `USE_DAMPING` dividing by $1+\beta$ with one conductivity field serving every component
- under `GRADIENT`, the inertia density summed by parts in time, formed before the store so the `u0` it reads is not yet overwritten
$$g_{m,c}\mathrel{-}=\frac{1}{\Delta t^2}v_c\left(u_c^t-2u_c^{t-1}+u_c^{t-2}\right)$$
- a pml's own launches amend `u2` after this kernel, which the sum by parts would miss, so `GRADIENT` is never compiled with one

### fused_kernel
`curl_kernel` and `fd_kernel` as one launch, bitwise the pair
**parallelization**
one block per tile of `FUSED_TILE` points, a thread per point; the block first forms the curl of its tile and a ring $R$ wide, the ring's points strided over the threads, then each thread updates its own point
**input args**
`u0, u1, u2`: as `fd_kernel`; `nu_pair` with `USE_MAGNETIC`, `nu`: as `curl_kernel`; `minv`, `damping, dt` with `USE_DAMPING`: as `fd_kernel`; `cs`: component stride; `e0..e2`: $1/\Delta x_d$, the curl's factors; `f0..f2`, `N0..N2`, `s0, s1`: as `fd_kernel`; under `GRADIENT`, after the geometry, `g_mass`, `v1`, `mf`: as `fd_kernel`, then `g_nu` with `USE_MAGNETIC`, the curls of both fields at the block's own pair points read off global memory with `e0..e2`
**internal args**
`sh`: `NPAIRS` planes of the weighted curl over the tile and its ring, zero where `curl_kernel` writes nothing
**how?**
- the ring's curl reads `u1` from global memory through `curl_component`, the update reads `sh` through `curl_force` with the tile strides `T`, so every value is the pair's own expression
- the curl scratch the pair needs is never allocated, and one launch replaces two; the ring recomputes $\left(1+2R/T_d\right)$ times the tile's curl per axis, which is why the caller takes it only while that stays under twice the tile: 2D at every order, 3D at order 2 on a GPU of at least `FUSED_SMS` multiprocessors, since a power-capped mobile one spends more on the ring than the launch saves

### blocked_kernel
`STEPS` steps of `curl_kernel` and `fd_kernel` between one load and one store of a tile, the excitation and the record included, bitwise the launches one at a time; 2D float32 only
**parallelization**
a 2D launch of `(TILE1, ROWS)` threads per block, one block per tile of `TILE0` $\times$ `TILE1` points; a thread owns `NODES` $=$ `TILE0 / ROWS` consecutive points of its column. Tiles overlap by a halo of `HALO` $=$ `STEPS` $\left(2R-1\right)$ points each side and write back only their core
**input args**
`u0, u1`: both components at $t-1, t$; `v0, v1`: the arrays receiving them at $t+S-1, t+S$; `minv`, `nu`, under `USE_DAMPING` `damping, dt`: as `curl_kernel` and `fd_kernel`; `signal, weights, num_sources, record, num_sensors, t0`, `source_starts, source_entries, sensor_starts, sensor_entries`: as the elastic `blocked_kernel`, entries `component node | point << 16`; `cs`: component stride; `e0, e1`: $1/\Delta x_d$; `f0, N0, f1, N1, s0`: as `fd_kernel`
**internal args**
`su, sh`: both components and the curl in shared memory, each with a guard ring $R$ wide, read by `curl_component` and `curl_force` through the tile strides `T`; `up, uc, mi, beta, tag`: per owned point and component in registers; `paired, moving`: bit masks of the owned pair points and of the components the update moves
**how?**
- per step the curl of the tile goes to shared memory, a barrier, then the update of both components, a barrier; a component the update skips, its own axis' staggered ghost, and every point off the interior keep their value of two steps back, as the plain buffers do
- the edge points of a tile read the guard ring and go wrong, one reach deeper every step; after `STEPS` steps the error stops short of the core
- the curl and the update are the plain kernels' expressions, the damped one rounded by `FMA_RN` as in the elastic `blocked_kernel`, and the source term rounded apart as `excitation_kernel` adds it; a conductor needs no refill, its zeroed `minv` holds the tangential field
- two sources on one point are refused by the caller: the excitation's atomics add them in no fixed order, so no single order is bitwise the plain run

### pml_curl_kernel, pml_force_kernel, pml_adjoint_curl_kernel, pml_adjoint_force_kernel, pml_adjoint_memory_kernel
Flat 1D launches over the slab of each lined axis: `pml_curl_kernel` after `curl_kernel`, `pml_force_kernel` after `fd_kernel`, their adjoints in the same places, and `pml_adjoint_memory_kernel` last in every adjoint step. They carry the terms [cuda_elastic](cuda_elastic.md) folds into its step kernels (`stress_memory`, `force_memory`, `settle_memory`), with `curl_term`, `divergence_term` and `add_curl` in place of the strain, divergence and stress helpers, and `h` in place of `sigma`
**input args**
flat over the slab rather than the grid, each takes the memory `aux`, its `profile`, the lined axis `e` and the slab rows `lo, hi` that `force_memory` of [cuda_elastic](cuda_elastic.md) takes, with `h`, `nu_pair` and `nu` of `curl_kernel` in place of `sigma` and the elastic material, and no `clamped` mask: a `Conductor` wall is already a zeroed `minv`. Their memory terms keep the graded radius of `curl_term` and `divergence_term`, whose transposes the adjoint launches already are, so a wall behind a layer is low order inside the layer alone
**how?**
- forwards, $\psi_k\leftarrow b\,\psi_k+a\,\partial_eE_k$ onto every pair point $\left(k,e\right)$ and $\zeta_c\leftarrow b\,\zeta_c+a\,\partial_eh_{ce}$ into the update; the component along `e` carries neither
- the adjoint pushes each memory back through the other pass, exactly as the elastic one does

The `h` scratch is allocated once by `define_step` and reused every step, the same trade [cuda_elastic](cuda_elastic.md) makes: each curl value is read by up to $2r$ updates, so forming it once costs one round of global traffic instead of recomputing every curl per reader
