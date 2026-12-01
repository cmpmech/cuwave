import math
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from cuwave.backend import cp
from cuwave.boundary import pad_for_sponge, sponge
from cuwave.elastic import ElasticWave, Relaxation
from cuwave.evals import l2_error
from cuwave.geometry import circle
from cuwave.optimization import Adam
from cuwave.signals import sineburst
from cuwave.utils import (
    Sensors,
    line,
    measure,
    misfit,
    misfit_gradient,
    resample,
    shots,
)
from cuwave.wave import grid_coords, stable_dt

# -------------------------------------- settings -------------------------------------
# discretization
PRECISION = "float32"
RESOLUTION = (192, 192)
SPACE_ORDER = 4
SPACE_ORDER_OBS = 6  # measurement is simulated more accurately than it is inverted
SAFETY = 0.9
SAFETY_OBS = 0.45  # measurement is stepped finer as well as wider

# physics
T = 2.0  # traversals per length (y) at the pressure wave speed
WAVESPEED_P, WAVESPEED_S, DENSITY = 1.0, 0.5, 1.0  # material, density known
AMPLITUDE, FREQUENCY, CYCLES = 1.0, 10.0, 2  # source
QUALITY = 30.0  # background Q of both moduli, attenuation 1
BAND, MECHANISMS = (3.0, 30.0), 3  # where the Zener body holds Q

# transducer: shots from below, receivers above, a transmission setup
NUM_SOURCES, NUM_SENSORS = 4, 24
ARRAY_SPAN = (0.1, 0.9)  # absolute values
NORMAL = (0.0, 1.0)
# geometry
LENGTHS = (1.0, 1.0)
# boundary
THICKNESS = 2.0  # sponge thickness in dominant shear wavelengths, every face
BETA = 0.05  # peak sponge damping
# defects: lossy inclusions, Q / ATTENUATION_DEFECT inside
DEFECTS = ((0.35, 0.6, 0.12), (0.68, 0.38, 0.08))  # centre x, centre y, radius
ATTENUATION_DEFECT = 4.0

# optimization
ITERS, LR = 100, 0.2
ATTENUATION_MAX = 10.0

RECORDED = 0.445314  # relative L2 error of the attenuation, default settings

# --------------------------------------- setup ---------------------------------------
dx = tuple(LENGTHS[d] / (RESOLUTION[d] - 3) for d in range(len(RESOLUTION)))
Lx, Ly = LENGTHS
Nx, pad, origin, region = pad_for_sponge(
    RESOLUTION, dx, THICKNESS * WAVESPEED_S / FREQUENCY
)
x0, y0 = origin  # where the region of interest starts

N = math.ceil(T / (SAFETY * stable_dt(dx, WAVESPEED_P, SPACE_ORDER))) + 1
N_obs = math.ceil(T / (SAFETY_OBS * stable_dt(dx, WAVESPEED_P, SPACE_ORDER))) + 1
dt, dt_obs = T / (N - 1), T / (N_obs - 1)
print(f"{WAVESPEED_S / (FREQUENCY * max(dx)):.0f} points per shear wavelength")

elastic_wave = lambda N, dt, space_order: ElasticWave(
    Nx,
    dx,
    N,
    dt,
    (8, 32),
    precision=PRECISION,
    space_order=space_order,
    density=DENSITY,
    wavespeed_p=WAVESPEED_P,
    wavespeed_s=WAVESPEED_S,
    relaxation=Relaxation(QUALITY, BAND, FREQUENCY, MECHANISMS),
)
sim = elastic_wave(N, dt, SPACE_ORDER)
gamma = cp.ones(sim.Nx_padded, dtype=sim.dtype)
# a relaxation takes no pml, so the faces carry a sponge, the same for both
damping = sponge(sim, gamma, pad, BETA)
start = cp.ones(sim.Nx_padded, dtype=sim.dtype)  # the background Q everywhere
sim = replace(sim, damping=damping, attenuation=start, gradients=("attenuation",))
sim_obs = replace(elastic_wave(N_obs, dt_obs, SPACE_ORDER_OBS), damping=damping)
print(f"sponge {pad} nodes per side at beta {BETA}, {Nx[0]} x {Nx[1]} nodes in total")

# ------------------------------------ measurement ------------------------------------
burst = lambda t: sineburst(t, AMPLITUDE, FREQUENCY, CYCLES)
t = np.linspace(0, T, N)
face = lambda y, count: line((x0 + ARRAY_SPAN[0], y), (x0 + ARRAY_SPAN[1], y), count)
source_coords, sensor_coords = face(y0, NUM_SOURCES), face(y0 + Ly, NUM_SENSORS)
sources = shots(sim, source_coords, burst(t), direction=NORMAL)
sensors = Sensors(sim, sensor_coords, direction=NORMAL)

t_obs = np.linspace(0, T, N_obs)
sources_obs = shots(sim_obs, source_coords, burst(t_obs), direction=NORMAL)
sensors_obs = Sensors(sim_obs, sensor_coords, direction=NORMAL)

coords = grid_coords(Nx, dx, dtype=sim.dtype)
defects = cp.zeros(sim.Nx_padded, dtype=cp.bool_)
for cx, cy, radius in DEFECTS:
    circle(coords, (x0 + cx * Lx, y0 + cy * Ly), radius, out=defects)
truth = cp.where(defects, ATTENUATION_DEFECT, 1.0).astype(sim.dtype)

cp.cuda.Stream.null.synchronize()
tic = time.time()
lossy = replace(sim_obs, attenuation=truth)
observed = [
    resample(record, dt_obs, dt, N)
    for record in measure(lossy, sources_obs, gamma, sensors_obs)
]
cp.cuda.Stream.null.synchronize()
print(
    f"{NUM_SOURCES} shots of {N_obs} steps recorded at {NUM_SENSORS} receivers: "
    f"{time.time() - tic:.1f}s"
)

# ------------------------------------ optimization -----------------------------------
# sponge is boundary and not material, so the optimizer never sees those nodes
design = cp.zeros(sim.Nx_padded, dtype=sim.dtype)
design[region] = 1.0

attenuation = start
optimizer = Adam(lr=LR)
history = []

cp.cuda.Stream.null.synchronize()
tic = time.time()
for iteration in range(ITERS):
    current = replace(sim, attenuation=attenuation)
    cost, gradients = misfit_gradient(current, sources, gamma, sensors, observed)
    step = optimizer.step(attenuation, gradients["attenuation"] * design)
    attenuation = cp.clip(step, 0.0, ATTENUATION_MAX)

    history.append(cost)
    print(f"{iteration}/{ITERS}: normalized misfit {cost / history[0]:.4e}")
# final misfit
current = replace(sim, attenuation=attenuation, gradients=())
history.append(misfit(current, sources, gamma, sensors, observed))
cp.cuda.Stream.null.synchronize()
print(f"{ITERS}/{ITERS}: normalized misfit {history[-1] / history[0]:.4e}")
print(f"elapsed time: {time.time() - tic:.1f}s")

# ------------------------------------- evaluation ------------------------------------
error = l2_error(attenuation[region], truth[region])
print(f"\nrelative L2 error of the attenuation: {error:.6f}")
for cx, cy, radius in DEFECTS:
    # node 1 sits at the origin of the coordinates
    centre = round((x0 + cx * Lx) / dx[0]) + 1, round((y0 + cy * Ly) / dx[1]) + 1
    found = float(attenuation[centre])
    print(
        f"defect at ({cx}, {cy}): Q {QUALITY / found:.1f} found, "
        f"{QUALITY / ATTENUATION_DEFECT:.1f} true"
    )

# ----------------------------------- postprocessing ----------------------------------
show_field = lambda ax, field: ax.imshow(
    cp.asnumpy(field[region]).T,
    origin="lower",
    extent=[x0, x0 + Lx, y0, y0 + Ly],
    cmap="hot",
    vmin=0,
    vmax=ATTENUATION_DEFECT,
)

fig, axes = plt.subplots(1, 3, figsize=(8, 3))
axes[0].semilogy(np.asarray(history) / history[0], "k")
panels = zip(axes[1:], (truth, attenuation), ("truth", "reconstruction"))
for ax, field, title in panels:
    show_field(ax, field)
    marker = dict(clip_on=False, zorder=3)
    ax.plot(sensor_coords[:, 0], sensor_coords[:, 1], "ko", ms=4, **marker)
    ax.plot(source_coords[:, 0], source_coords[:, 1], "ro", ms=4, **marker)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
plt.show()

assert abs(error / RECORDED - 1.0) < 1e-2, error
