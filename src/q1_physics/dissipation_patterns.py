"""
Dissipative structure toy model with a dark, glowing visualization.

We simulate particles in a 2D box subject to:
- Random kicks (thermal noise)
- Friction (dissipation)
- An energy *driver* that injects kinetic energy

Two modes:
- Closed system: no driver after t = 0 → energy decays, uniform noise.
- Open system: continuous energy injection near the center → persistent
  circulating/clustered patterns (a simple dissipative structure).

The goal is not realism but an intuitive picture of
"order maintained by energy flow".
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# Simulation parameters
N_PARTICLES = 500
BOX_SIZE = 1.0

DT = 0.02
FRICTION = 0.08  # velocity damping per step
NOISE_STD = 0.4  # random kicks (thermal agitation)

# Driver parameters (open system)
DRIVER_STRENGTH = 2.0
DRIVER_RADIUS = 0.25

# Visualization parameters
BACKGROUND_COLOR = "#050510"
PARTICLE_BASE_COLOR = np.array([0.3, 0.8, 1.0])  # cyan-ish


def init_state(seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, BOX_SIZE, N_PARTICLES)
    y = rng.uniform(0, BOX_SIZE, N_PARTICLES)
    vx = rng.normal(0, 0.1, N_PARTICLES)
    vy = rng.normal(0, 0.1, N_PARTICLES)
    return x, y, vx, vy, rng


def driver_field(x, y):
    """
    Simple central driver: particles near the center are pushed into a
    rotating flow (like a crude convection roll).
    """
    cx = cy = BOX_SIZE / 2.0
    dx = x - cx
    dy = y - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-8

    # Only apply strong driving inside a radius
    mask = r < DRIVER_RADIUS

    # Tangential direction around the center (perpendicular to radius)
    tx = -dy / r
    ty = dx / r

    fx = np.zeros_like(x)
    fy = np.zeros_like(y)
    fx[mask] = DRIVER_STRENGTH * tx[mask]
    fy[mask] = DRIVER_STRENGTH * ty[mask]
    return fx, fy


def step(x, y, vx, vy, rng, open_system: bool):
    # Random thermal kicks
    vx += rng.normal(0, NOISE_STD, N_PARTICLES) * np.sqrt(DT)
    vy += rng.normal(0, NOISE_STD, N_PARTICLES) * np.sqrt(DT)

    # Driver injects energy only in open system
    if open_system:
        fx, fy = driver_field(x, y)
        vx += fx * DT
        vy += fy * DT

    # Friction (dissipation)
    vx *= (1.0 - FRICTION)
    vy *= (1.0 - FRICTION)

    # Update positions
    x += vx * DT
    y += vy * DT

    # Reflective boundaries
    for arr, v in ((x, vx), (y, vy)):
        out_low = arr < 0.0
        out_high = arr > BOX_SIZE
        v[out_low | out_high] *= -1.0
        arr[out_low] = -arr[out_low]
        arr[out_high] = 2 * BOX_SIZE - arr[out_high]

    return x, y, vx, vy


def kinetic_energy(vx, vy):
    return 0.5 * (vx * vx + vy * vy).mean()


def make_figure():
    plt.style.use("dark_background")
    fig, (ax_closed, ax_open) = plt.subplots(1, 2, figsize=(10, 5))

    for ax in (ax_closed, ax_open):
        ax.set_xlim(0, BOX_SIZE)
        ax.set_ylim(0, BOX_SIZE)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(BACKGROUND_COLOR)

    ax_closed.set_title("Closed system\n(no energy in → patterns die)")
    ax_open.set_title("Open system\n(energy flow → persistent structure)")

    # Glowing look using many faint points
    scat_closed = ax_closed.scatter(
        [], [], s=8, c=[PARTICLE_BASE_COLOR], alpha=0.0, edgecolors="none"
    )
    scat_open = ax_open.scatter(
        [], [], s=8, c=[PARTICLE_BASE_COLOR], alpha=0.0, edgecolors="none"
    )

    # We'll draw glow manually via a second, larger scatter
    glow_closed = ax_closed.scatter(
        [], [], s=40, c=[PARTICLE_BASE_COLOR], alpha=0.06, edgecolors="none"
    )
    glow_open = ax_open.scatter(
        [], [], s=40, c=[PARTICLE_BASE_COLOR], alpha=0.06, edgecolors="none"
    )

    text_closed = ax_closed.text(
        0.02,
        0.96,
        "",
        transform=ax_closed.transAxes,
        ha="left",
        va="top",
        color="white",
        fontsize=9,
    )
    text_open = ax_open.text(
        0.02,
        0.96,
        "",
        transform=ax_open.transAxes,
        ha="left",
        va="top",
        color="white",
        fontsize=9,
    )

    return (
        fig,
        scat_closed,
        scat_open,
        glow_closed,
        glow_open,
        text_closed,
        text_open,
    )


def main():
    # Closed and open systems share initial conditions for comparison
    x_c, y_c, vx_c, vy_c, rng_c = init_state(seed=1)
    x_o, y_o, vx_o, vy_o, rng_o = init_state(seed=1)

    (
        fig,
        scat_closed,
        scat_open,
        glow_closed,
        glow_open,
        text_closed,
        text_open,
    ) = make_figure()

    energies_closed = []
    energies_open = []

    def update(frame):
        nonlocal x_c, y_c, vx_c, vy_c, x_o, y_o, vx_o, vy_o

        x_c, y_c, vx_c, vy_c = step(x_c, y_c, vx_c, vy_c, rng_c, open_system=False)
        x_o, y_o, vx_o, vy_o = step(x_o, y_o, vx_o, vy_o, rng_o, open_system=True)

        # Energies (for text overlay)
        Ec = kinetic_energy(vx_c, vy_c)
        Eo = kinetic_energy(vx_o, vy_o)
        energies_closed.append(Ec)
        energies_open.append(Eo)

        # Update scatter positions
        closed_pos = np.column_stack((x_c, y_c))
        open_pos = np.column_stack((x_o, y_o))

        scat_closed.set_offsets(closed_pos)
        glow_closed.set_offsets(closed_pos)

        scat_open.set_offsets(open_pos)
        glow_open.set_offsets(open_pos)

        # Make brightness respond to energy (slightly)
        base_alpha = 0.8
        glow_alpha = 0.06
        scat_closed.set_alpha(base_alpha)
        scat_open.set_alpha(base_alpha)
        glow_closed.set_alpha(glow_alpha * (1.0 + Ec))
        glow_open.set_alpha(glow_alpha * (1.0 + Eo))

        text_closed.set_text(f"⟨E_kin⟩ ≈ {Ec:.3f}")
        text_open.set_text(f"⟨E_kin⟩ ≈ {Eo:.3f}")

        return (
            scat_closed,
            scat_open,
            glow_closed,
            glow_open,
            text_closed,
            text_open,
        )

    anim = FuncAnimation(
        fig, update, interval=int(DT * 1000), blit=True, save_count=0
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

