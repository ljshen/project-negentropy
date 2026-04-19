"""
Turing-like pattern formation via a simple Gray–Scott reaction–diffusion model.

This is a canonical example of a dissipative structure:
- A uniform state is unstable in the presence of diffusion + reaction.
- With continuous "feed" and "removal" terms (open system), the system
  self-organizes into stable spatial patterns (spots / stripes).

We visualize the concentration of species V on a dark background and
let the patterns glow.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# Grid parameters
NX, NY = 150, 150
DX = 1.0
DT = 1.0  # time step for explicit Euler (small enough to be stable)

# Diffusion coefficients (same for all panels)
DU = 0.16
DV = 0.08

# Gray–Scott parameter sets (feed F, kill K) for different patterns
PARAM_SETS = [
    {"F": 0.035, "K": 0.060, "label": "spots"},
    {"F": 0.040, "K": 0.060, "label": "stripes"},
    {"F": 0.020, "K": 0.050, "label": "waves"},
    {"F": 0.060, "K": 0.062, "label": "chaotic / mixed"},
]

# Visualization
BACKGROUND_COLOR = "#050510"


def laplacian(Z):
    """
    2D Laplacian with periodic boundary conditions using a 5-point stencil.
    """
    return (
        -4 * Z
        + np.roll(Z, 1, axis=0)
        + np.roll(Z, -1, axis=0)
        + np.roll(Z, 1, axis=1)
        + np.roll(Z, -1, axis=1)
    ) / (DX * DX)


def init_state(seed: int = 0):
    rng = np.random.default_rng(seed)

    # Start mostly U ~ 1, V ~ 0 (uniform high-U state)
    U = np.ones((NY, NX), dtype=float)
    V = np.zeros((NY, NX), dtype=float)

    # Add a small perturbation: square region in the center seeded with V
    cx, cy = NX // 2, NY // 2
    r = 10
    U[cy - r : cy + r, cx - r : cx + r] = 0.50
    V[cy - r : cy + r, cx - r : cx + r] = 0.25

    # Add a bit of random noise so the symmetry can break
    U += 0.01 * rng.standard_normal((NY, NX))
    V += 0.01 * rng.standard_normal((NY, NX))
    U = np.clip(U, 0.0, 1.0)
    V = np.clip(V, 0.0, 1.0)

    return U, V


def step(U, V, F, K):
    """
    One Gray–Scott time step with explicit Euler integration.
    Open system: F, K terms represent external feed/removal.
    """
    Lu = laplacian(U)
    Lv = laplacian(V)

    # Reaction term: U + 2V -> 3V (autocatalytic production of V)
    UVV = U * V * V

    # Gray–Scott equations
    dU = DU * Lu - UVV + F * (1.0 - U)
    dV = DV * Lv + UVV - (F + K) * V

    U += DT * dU
    V += DT * dV

    # Keep concentrations in [0, 1]
    np.clip(U, 0.0, 1.0, out=U)
    np.clip(V, 0.0, 1.0, out=V)

    return U, V


def main():
    plt.style.use("dark_background")

    # One panel per (F, K) set
    n_panels = len(PARAM_SETS)
    n_rows, n_cols = 2, 2

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(8, 8), squeeze=False
    )
    fig.suptitle("Gray–Scott reaction–diffusion (U/V) with varying F, K", color="white")

    # State per panel
    states = []
    images = []
    texts = []

    for ax, params in zip(axes.flatten(), PARAM_SETS):
        U, V = init_state(seed=0)
        states.append({"U": U, "V": V, "F": params["F"], "K": params["K"]})

        ax.set_axis_off()
        ax.set_facecolor(BACKGROUND_COLOR)
        title = f"F={params['F']:.3f}, K={params['K']:.3f} ({params['label']})"
        ax.set_title(title, color="white", fontsize=9)

        im = ax.imshow(
            V,
            cmap="magma",
            interpolation="bilinear",
            vmin=0.0,
            vmax=0.6,
        )
        images.append(im)

        txt = ax.text(
            0.02,
            0.96,
            "",
            color="white",
            fontsize=7,
            ha="left",
            va="top",
            transform=ax.transAxes,
        )
        texts.append(txt)

    def update(frame):
        artists = []
        for idx, state in enumerate(states):
            U = state["U"]
            V = state["V"]
            F = state["F"]
            K = state["K"]

            # Several small steps per frame for faster visible evolution
            for _ in range(10):
                U, V = step(U, V, F, K)

            state["U"], state["V"] = U, V

            images[idx].set_data(V)
            texts[idx].set_text(f"t ≈ {frame * 10 * DT}")
            artists.extend([images[idx], texts[idx]])

        return artists

    anim = FuncAnimation(
        fig, update, interval=40, blit=True, save_count=0
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

