"""
Simple, didactic Rayleigh–Bénard demo with Matplotlib animation.

This is NOT a full Navier–Stokes solver. Instead it:
- Starts from a linear hot-bottom / cold-top temperature profile.
- Adds random fluctuations.
- Gradually amplifies a convection-roll mode when an effective
  "Rayleigh parameter" exceeds a threshold.

Goal: visually illustrate the *idea* of a conduction state becoming
unstable and turning into convection rolls (a dissipative structure).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# Grid and parameters
NX, NY = 200, 80
LX, LY = 2.0, 1.0
X = np.linspace(0.0, LX, NX)[None, :]
Y = np.linspace(0.0, LY, NY)[:, None]

DT = 0.02  # animation time step (conceptual, not physical)

T_HOT = 1.0
T_COLD = 0.0

# "Rayleigh" control parameter: 0 → pure conduction, 1 → strong rolls
RA_EFFECTIVE = 1.0
RA_CRITICAL = 0.3

# Visualization
CMAP = "RdBu_r"
BACKGROUND = "#050510"


def initial_temperature(seed: int = 0):
    rng = np.random.default_rng(seed)
    # Linear conduction base state
    T0 = T_HOT + (T_COLD - T_HOT) * (Y / LY)
    # Small random fluctuations
    noise = 0.02 * rng.standard_normal((NY, NX))
    T = T0 + noise
    # Enforce boundary temperatures exactly
    T[0, :] = T_HOT
    T[-1, :] = T_COLD
    return T


def convection_mode(k: int = 3):
    """
    A simple convection-roll temperature perturbation mode:
      hot plumes rising, cold plumes sinking in between.
    """
    # Vertical structure: strongest in the middle, zero at boundaries
    vertical = np.sin(np.pi * Y / LY)  # (NY, 1)
    # Horizontal structure: k pairs of rolls
    horizontal = np.sin(2.0 * np.pi * k * X / LX)  # (1, NX)
    mode = vertical * horizontal
    # Normalize so max amplitude is ~1
    mode /= np.max(np.abs(mode))
    return mode


def update_temperature(T, t, mode, ra_effective):
    """
    Toy update rule:
    - Always relax a bit toward pure conduction (diffusion).
    - If ra_effective > RA_CRITICAL, gradually add the roll mode.
    """
    # Conduction profile
    T_cond = T_HOT + (T_COLD - T_HOT) * (Y / LY)

    # Simple relaxation toward conduction (like diffusion)
    relax_rate = 0.1
    T = T + DT * relax_rate * (T_cond - T)

    # Once "Ra" is above threshold, add convection pattern
    if ra_effective > RA_CRITICAL:
        strength = (ra_effective - RA_CRITICAL) / (1.0 - RA_CRITICAL)
        strength = np.clip(strength, 0.0, 1.0)
        # Slowly ramp up over time so you see the transition
        ramp = 1.0 - np.exp(-0.2 * t)
        amplitude = 0.25 * strength * ramp
        T = T + amplitude * mode

    # Enforce fixed-temperature boundaries
    T[0, :] = T_HOT
    T[-1, :] = T_COLD
    return T


def main():
    plt.style.use("dark_background")

    T = initial_temperature()
    mode = convection_mode(k=4)  # number of roll pairs across the box

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_facecolor(BACKGROUND)

    extent = [0.0, LX, 0.0, LY]
    im = ax.imshow(
        T,
        origin="lower",
        extent=extent,
        cmap=CMAP,
        vmin=T_COLD,
        vmax=T_HOT,
        interpolation="bilinear",
    )

    txt = ax.text(
        0.02,
        0.96,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="white",
        fontsize=9,
    )

    ax.set_title(
        "Rayleigh–Bénard: conduction → convection rolls (didactic demo)",
        color="white",
        fontsize=10,
    )

    t = 0.0

    def update(frame):
        nonlocal T, t
        t += DT

        T[:] = update_temperature(T, t, mode, RA_EFFECTIVE)
        im.set_data(T)

        state = "conduction" if RA_EFFECTIVE <= RA_CRITICAL else "convection"
        txt.set_text(f"t ≈ {t:.2f},  Ra_eff = {RA_EFFECTIVE:.2f} ({state})")
        return im, txt

    anim = FuncAnimation(
        fig, update, interval=40, blit=True, save_count=0
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


