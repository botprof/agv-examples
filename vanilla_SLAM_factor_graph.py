"""
Example vanilla_SLAM_factor_graph.py
Author: Sina Qahremani <sina.q@queensu.ca>
GitHub: https://github.com/botprof/agv-examples
"""

# SIMULATION SETUP

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button


rng = np.random.default_rng(7)
T = 1.0                         # Sample period [s]
STEPS_PER_SIDE = 10
N = 4 * STEPS_PER_SIDE + 1       # Number of vehicle positions
SENSOR_RANGE = 5.5               # [m]

INTERVAL = 450                   # Animation interval [ms]
SAVE_ANIMATION = False           # Change to True to save the animation

# Noise covariances [m^2] (cost weights are the inverses P0^{-1}, Q^{-1}, R^{-1})
P0 = (1e-3)**2 * np.eye(2)       # prior on q_0 (tight ≈ fixed origin)
Q = (0.35)**2 * np.eye(2)        # motion
R = (0.20)**2 * np.eye(2)        # measurement
q_bar0 = np.zeros(2)             # prior mean: q_0 ~ N(q_bar0, P0)

# %%
# CREATE A MAP AND A TRUE VEHICLE TRAJECTORY

# True feature positions
f_map = np.array([[2., 2.], [8., 2.], [8., 8.], [2., 8.], [5., 5.]])
m = len(f_map)

# Drive an omnidirectional vehicle around a square
u = np.repeat([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]],
              STEPS_PER_SIDE, axis=0)

# %%
# VEHICLE AND SENSOR MODELS


# Discrete-time omnidirectional vehicle model
def vehicle(x, u, T):
    x_new = x + T * u
    return x_new


# Function to measure relative position to features in map (within range)
def f_sensor(x, f_map, R, sensor_range):

    # Find the number of features available
    m = len(f_map)

    # Return (feature index, noisy relative measurement) for in-range features
    measurements = []
    for i in range(m):
        relative = f_map[i] - x
        if np.linalg.norm(relative) <= sensor_range:
            z = relative + np.sqrt(np.diag(R)) * rng.normal(0, 1, 2)
            measurements.append((i, z))

    return measurements


# True vehicle trajectory
q_true = np.zeros((N, 2))
for k in range(1, N):
    q_true[k] = vehicle(q_true[k - 1], u[k - 1], T)

# %%
# FACTOR GRAPH SLAM FUNCTIONS


def solve_slam(factors):
    """Batch WLS for vehicle and feature positions observed so far.

    Cost:
        J(xi) = e_p^T P0^{-1} e_p
              + sum_k e_q_k^T Q^{-1} e_q_k
              + sum_{k,i} e_z^T R^{-1} e_z
    with
        e_p   = q_bar0 - q_0
        e_q_k = q_{k+1} - (q_k + T u_k)
        e_z   = z_k^{(i)} - (l_i - q_k)
    """

    # State ordering: q_0, ..., q_(N-1), l_1, ..., l_m
    H = np.zeros((len(factors), N + m))
    y = np.zeros((len(factors), 2))
    s = np.zeros(len(factors))

    for j, (kind, a, b, measurement, Cov) in enumerate(factors):
        if kind == "prior":
            # e_p = q_bar0 - q_0  =>  q_0 ≈ q_bar0
            H[j, a] = 1.0
            y[j, :] = measurement
        else:
            # motion / meas: x_b - x_a ≈ measurement
            # motion: e_q = q_b - q_a - T u
            # meas:   e_z = z - (l_i - q_k) = z - (x_b - x_a)
            H[j, a] = -1.0
            H[j, b] = 1.0
            y[j, :] = measurement
        # Cov = s^2 I, so whitening uses s = sqrt(Cov[0,0])
        s[j] = np.sqrt(Cov[0, 0])

    # Omit variables not yet in the graph (e.g. unseen landmarks).
    # q_0 stays active through the prior factor.
    active = np.any(H != 0, axis=0)
    xi_hat = np.full((N + m, 2), np.nan)

    if np.any(active):
        # Whitening: same as solving (A^T W A) xi = A^T W b with W = Cov^{-1}
        A = H[:, active] / s[:, None]
        b = y / s[:, None]
        solution, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        assert rank == np.sum(active)
        xi_hat[active, :] = solution

    return xi_hat


# %%
# RUN THE SLAM PROBLEM

# A factor is (kind, a, b, measurement, Cov) with Cov in {P0, Q, R}.
# kind: "prior" | "motion" | "meas"
# Save the graph and its solution at each sample for animation playback.
factors = [("prior", 0, 0, q_bar0, P0)]
graph_history = []
estimate_history = []

for k in range(N):
    # Motion factor: e_q = q_k - q_{k-1} - T u_{k-1}
    if k > 0:
        factors.append(("motion", k - 1, k, T * u[k - 1], Q))

    # Measurement factors: e_z = z - (l_i - q_k)  (known data association)
    for i, z in f_sensor(q_true[k], f_map, R, SENSOR_RANGE):
        factors.append(("meas", k, N + i, z, R))

    # solve the whole graph using only information up to time k.
    # Earlier vehicle positions can change when new factors are added.
    xi_hat = solve_slam(factors)
    graph_history.append(factors.copy())
    estimate_history.append(xi_hat)


# %%
# MAKE AN ANIMATION
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 7.4),
                              gridspec_kw={"width_ratios": [1, 2.2]})

fig.subplots_adjust(left=0.06, right=0.98, bottom=0.25, top=0.81, wspace=0.22)

# Graph coordinates for visulaizing the factor graph
# are only for drawing, not physical positions.
graph_q = np.column_stack((np.arange(N), np.zeros(N)))
graph_l = np.column_stack((np.linspace(2, N - 3, m),
                           -3.2 - 0.7 * (np.arange(m) % 2)))
graph_pos = np.vstack((graph_q, graph_l))


def draw_factor(a, b, color, alpha=1.0, size=4):
    """Draw two edges and a square factor node between two variables."""
    p, r = graph_pos[a], graph_pos[b]
    center = (p + r) / 2
    ax2.plot([p[0], r[0]], [p[1], r[1]], "-", color=color,
             alpha=alpha, linewidth=1, zorder=1)
    ax2.plot(*center, "s", color=color, alpha=alpha,
             markersize=size, zorder=2)


def draw_frame(k):
    """Draw the map and the factor graph at sample k."""
    factors_k = graph_history[k]
    xi = estimate_history[k]
    q_hat = xi[:k + 1]
    l_hat = xi[N:]
    seen = np.isfinite(l_hat[:, 0])

    # LEFT: VEHICLE AND MAP
    ax1.clear()
    ax1.plot(*q_true[:k + 1].T, "C0-", label="True trajectory")
    ax1.plot(*q_hat.T, "C1o-", markersize=3, label="SLAM trajectory")
    ax1.plot(*f_map.T, "C0*", markersize=12, label="True feature")
    ax1.plot(*l_hat[seen].T, "C1x", markersize=8, label="Estimated feature")
    ax1.plot(*q_true[k], "C0o", markersize=8)
    ax1.plot(*q_hat[-1], "C1o", markersize=8)

    # Draw this sample's noisy relative measurements in green.
    for kind, a, b, z, Cov in factors_k:
        if kind == "meas" and a == k:
            end = q_true[k] + z
            ax1.plot([q_true[k, 0], end[0]], [q_true[k, 1], end[1]],
                     "C2--", linewidth=1, alpha=0.8)
            ax1.plot(*end, "C2.", markersize=5)

    for i in range(m):
        ax1.annotate(rf"$\ell_{{{i+1}}}$", f_map[i], xytext=(5, 7),
                     textcoords="offset points", color="C0")

    ax1.set_title("Vehicle and map estimates")
    ax1.set_xlabel(r"$x$ [m]")
    ax1.set_ylabel(r"$y$ [m]")
    ax1.set_aspect("equal")
    ax1.set_xlim([-1, 11])
    ax1.set_ylim([-1, 11])
    ax1.grid(color="0.93")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
               ncol=2, fontsize=8, frameon=False)

    # RIGHT: FACTOR GRAPH (circles = variables, squares = factors)
    ax2.clear()
    # Prior factor on q_0
    ax2.plot([-1.2, 0], [0, 0], "k-", linewidth=1)
    ax2.plot(-1.2, 0, "ks", markersize=3.5)
    ax2.text(-1.2, 0.48, "Prior", ha="center", fontsize=8)

    # Draw old factors first; highlight all newly added factors.
    for kind, a, b, z, Cov in factors_k:
        if kind == "prior":
            continue
        motion = kind == "motion"
        new = (b == k) if motion else (a == k)
        color = "C0" if motion else "C2"
        draw_factor(a, b, color, alpha=1.0 if new else (0.8 if motion else 0.20),
                    size=3.5 if new else 3)

    # Draw only the variables that currently exist in the graph.
    ax2.plot(*graph_q[:k + 1].T, "o", markerfacecolor="white",
             markeredgecolor="C0", markersize=6, zorder=3)
    ax2.plot(*graph_q[k], "C0o", markersize=8, zorder=4)
    ax2.plot(*graph_l[seen].T, "o", markerfacecolor="white",
             markeredgecolor="C1", markersize=11, zorder=3)

    for j in range(0, k + 1, 5):
        if j != k:
            ax2.text(j, 0.26, rf"$q_{{{j}}}$", ha="center", va="top", fontsize=9)
    ax2.text(k, 0.26, rf"$q_{{{k}}}$", color="C0", ha="center", va="top")
    for i in np.flatnonzero(seen):
        ax2.text(graph_l[i, 0], graph_l[i, 1] - 0.35,
                 rf"$\ell_{{{i+1}}}$", ha="center", color="C1")

    # Legend entries (empty plots are used only to identify symbols).
    ax2.plot([], [], "o", mfc="white", mec="C0", label="Vehicle variable")
    ax2.plot([], [], "o", mfc="white", mec="C1", label="Feature variable")
    ax2.plot([], [], "C0s", label="Motion factor")
    ax2.plot([], [], "C2s", label="Measurement factor")
    ax2.plot([], [], "ks", label=r"Prior on $q_0$")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02),
               ncol=3, fontsize=8, frameon=False)
    ax2.set_xlim(-2.6, N + 0.5)
    ax2.set_ylim(-4.7, 0.85)
    ax2.axis("off")
    ax2.set_title("Factor graph")

    fig.canvas.draw_idle()


# %%
# ANIMATION CONTROLS


frame = 0
playing = False


def pause():
    global playing
    playing = False
    timer.stop()
    play_button.label.set_text("Play")
    fig.canvas.draw_idle()


def toggle_play(event=None):
    global playing, frame
    if playing:
        pause()
    else:
        if frame == N - 1:
            frame = 0
            draw_frame(frame)
        playing = True
        play_button.label.set_text("Pause")
        timer.start()
        fig.canvas.draw_idle()


def advance():
    global frame
    if frame < N - 1:
        frame += 1
        draw_frame(frame)
    if frame == N - 1:
        pause()


def step(delta):
    global frame
    pause()
    frame = int(np.clip(frame + delta, 0, N - 1))
    draw_frame(frame)


def reset(event=None):
    global frame
    pause()
    frame = 0
    draw_frame(frame)


def on_key(event):
    if event.key == " ":
        toggle_play()
    elif event.key == "right":
        step(1)
    elif event.key == "left":
        step(-1)
    elif event.key == "r":
        reset()


# Save before adding buttons so they do not appear in the GIF.
if SAVE_ANIMATION:
    FuncAnimation(fig, draw_frame, frames=N, interval=INTERVAL).save(
        "vanilla_SLAM_factor_graph.gif", writer="pillow", fps=int(1000 / INTERVAL)
    )

play_button = Button(fig.add_axes([0.30, 0.035, 0.10, 0.055]), "Play")
back_button = Button(fig.add_axes([0.41, 0.035, 0.10, 0.055]), "Previous")
next_button = Button(fig.add_axes([0.52, 0.035, 0.10, 0.055]), "Next")
reset_button = Button(fig.add_axes([0.63, 0.035, 0.10, 0.055]), "Reset")
play_button.on_clicked(toggle_play)
back_button.on_clicked(lambda event: step(-1))
next_button.on_clicked(lambda event: step(1))
reset_button.on_clicked(reset)
fig.canvas.mpl_connect("key_press_event", on_key)

timer = fig.canvas.new_timer(interval=INTERVAL)
timer.add_callback(advance)
draw_frame(frame)
plt.show()

