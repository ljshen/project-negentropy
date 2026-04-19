"""
Two-compartment entropy demo: pure diffusion vs. an active-pump "cell".

Left: closed system with passive diffusion only.
Right: open system with an active pump near the right wall that uses
       energy to push particles back to the left (low-entropy state).

Both systems start from the same low-entropy configuration. We compare
their entropy S = ln(Ω) over time, where Ω = C(N, k) counts the number of
ways to arrange k particles on the left and N - k on the right.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.special import gammaln


# Parameters
N_PARTICLES = 200
BOX_WIDTH = 2.0
BOX_HEIGHT = 1.0
LEFT_BOUND = 0.0
RIGHT_BOUND = BOX_WIDTH
BOTTOM = 0.0
TOP = BOX_HEIGHT
MID_X = BOX_WIDTH / 2.0  # boundary between left and right halves
STEP_SIZE = 0.02
DT = 0.05  # time step for animation

# Active pump parameters (for the right panel only)
PUMP_REGION_X_MIN = 1.6          # start of pump region near right wall
PUMP_REGION_X_MAX = BOX_WIDTH    # end of pump region
PUMP_PROB = 0.3                  # probability to pump a particle each step
PUMP_TARGET_MIN = 0.0            # where pumped particles appear (left side)
PUMP_TARGET_MAX = 0.3


def entropy(n_total, k_left):
    """
    Statistical entropy S = ln(C(N,k)) for N particles with k on left half.
    """
    if k_left <= 0 or k_left >= n_total:
        return 0.0  # single microstate
    return gammaln(n_total + 1) - gammaln(k_left + 1) - gammaln(n_total - k_left + 1)


def brownian_step(x, y):
    """
    Unbiased Brownian step with reflecting boundaries.
    """
    dx = np.random.normal(0, STEP_SIZE, N_PARTICLES)
    dy = np.random.normal(0, STEP_SIZE, N_PARTICLES)
    x = np.clip(x + dx, LEFT_BOUND, RIGHT_BOUND)
    y = np.clip(y + dy, BOTTOM, TOP)
    return x, y


def apply_pump(x, y):
    """
    Active pump: particles in the pump region are moved back to the left
    with probability PUMP_PROB. This models an energy-consuming process
    that exports entropy to keep left-side occupancy high.
    """
    in_region = (x >= PUMP_REGION_X_MIN) & (x <= PUMP_REGION_X_MAX)
    to_pump = in_region & (np.random.rand(N_PARTICLES) < PUMP_PROB)
    if np.any(to_pump):
        x[to_pump] = np.random.uniform(PUMP_TARGET_MIN, PUMP_TARGET_MAX, to_pump.sum())
    return x, y


def main():
    # Shared initial state: all particles on the left
    np.random.seed(42)
    x0 = np.random.uniform(0.0, 0.15, N_PARTICLES)
    y0 = np.random.uniform(BOTTOM, TOP, N_PARTICLES)

    # Copy for two systems: pure diffusion vs active pump
    x_diff, y_diff = x0.copy(), y0.copy()
    x_pump, y_pump = x0.copy(), y0.copy()

    # History for entropy plot
    entropy_diff = []
    entropy_pump = []
    time_history = []

    # Figure: top row = configurations, bottom row = entropies
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax_box_diff, ax_box_pump = axes[0]
    ax_S_diff, ax_S_pump = axes[1]

    # --- Top row: particle configurations ---
    scat_diff = ax_box_diff.scatter(
        x_diff, y_diff, s=8, c="steelblue", alpha=0.8, edgecolors="none"
    )
    ax_box_diff.axvline(
        MID_X, color="gray", linestyle="--", linewidth=1, label="Left | Right"
    )
    ax_box_diff.set_xlim(LEFT_BOUND, RIGHT_BOUND)
    ax_box_diff.set_ylim(BOTTOM, TOP)
    ax_box_diff.set_aspect("equal")
    ax_box_diff.set_xlabel("x")
    ax_box_diff.set_ylabel("y")
    ax_box_diff.set_title("Closed system: pure diffusion")
    ax_box_diff.legend(loc="upper right")

    scat_pump = ax_box_pump.scatter(
        x_pump, y_pump, s=8, c="crimson", alpha=0.8, edgecolors="none"
    )
    ax_box_pump.axvline(
        MID_X, color="gray", linestyle="--", linewidth=1, label="Left | Right"
    )
    ax_box_pump.axvspan(
        PUMP_REGION_X_MIN,
        PUMP_REGION_X_MAX,
        color="orange",
        alpha=0.15,
        label="Active pump region",
    )
    ax_box_pump.set_xlim(LEFT_BOUND, RIGHT_BOUND)
    ax_box_pump.set_ylim(BOTTOM, TOP)
    ax_box_pump.set_aspect("equal")
    ax_box_pump.set_xlabel("x")
    ax_box_pump.set_ylabel("y")
    ax_box_pump.set_title("Open system: active pump (\"cell\")")
    ax_box_pump.legend(loc="upper right")

    # --- Bottom row: entropy vs time for each system separately ---
    line_S_diff, = ax_S_diff.plot([], [], "b-", linewidth=2)
    ax_S_diff.set_xlim(0, 100)
    S_max = entropy(N_PARTICLES, N_PARTICLES // 2)  # max entropy at k ≈ N/2
    ax_S_diff.set_ylim(0, S_max * 1.05)
    ax_S_diff.set_xlabel("Time (steps)")
    ax_S_diff.set_ylabel(r"Entropy $S = \ln(\Omega)$")
    ax_S_diff.set_title("Closed system entropy (pure diffusion)")
    ax_S_diff.grid(True, alpha=0.3)

    line_S_pump, = ax_S_pump.plot([], [], "r-", linewidth=2)
    ax_S_pump.set_xlim(0, 100)
    ax_S_pump.set_ylim(0, S_max * 1.05)
    ax_S_pump.set_xlabel("Time (steps)")
    ax_S_pump.set_ylabel(r"Entropy $S = \ln(\Omega)$")
    ax_S_pump.set_title("Open system entropy (with active pump)")
    ax_S_pump.grid(True, alpha=0.3)

    def update(frame):
        nonlocal x_diff, y_diff, x_pump, y_pump

        # Step each system
        x_diff, y_diff = brownian_step(x_diff, y_diff)
        x_pump, y_pump = brownian_step(x_pump, y_pump)
        x_pump, y_pump = apply_pump(x_pump, y_pump)

        # Entropies
        k_left_diff = np.sum(x_diff < MID_X)
        k_left_pump = np.sum(x_pump < MID_X)
        S_diff = entropy(N_PARTICLES, k_left_diff)
        S_p = entropy(N_PARTICLES, k_left_pump)

        entropy_diff.append(S_diff)
        entropy_pump.append(S_p)
        time_history.append(len(time_history))

        # Update scatters
        scat_diff.set_offsets(np.column_stack((x_diff, y_diff)))
        scat_pump.set_offsets(np.column_stack((x_pump, y_pump)))

        # Update entropy curves
        line_S_diff.set_data(time_history, entropy_diff)
        line_S_pump.set_data(time_history, entropy_pump)

        # Expand x-limits as needed
        if len(time_history) > 50:
            for ax in (ax_S_diff, ax_S_pump):
                ax.set_xlim(0, max(100, len(time_history) * 1.05))

        return scat_diff, scat_pump, line_S_diff, line_S_pump

    anim = FuncAnimation(
        fig, update, interval=int(DT * 1000), blit=True, save_count=0
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

