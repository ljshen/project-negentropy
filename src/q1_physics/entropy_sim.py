"""
Particle diffusion box simulation with statistical entropy.
Particles start on the left (low entropy) and diffuse via Brownian motion.
Entropy S = ln(Ω) where Ω = C(N,k) = number of ways to distribute N particles
between left and right halves (k on left, N-k on right).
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

# For entropy: S = ln(Ω) = ln(C(N,k)) = ln(N!) - ln(k!) - ln((N-k)!)
# Using gammaln: ln(n!) = gammaln(n+1)
def entropy(n_total, k_left):
    """Statistical entropy S = ln(C(N,k)) for N particles with k on left half."""
    if k_left <= 0 or k_left >= n_total:
        return 0.0  # single microstate
    return gammaln(n_total + 1) - gammaln(k_left + 1) - gammaln(n_total - k_left + 1)


def main():
    # Initial state: all particles on the far left (x in [0, 0.2] or similar)
    np.random.seed(42)
    x = np.random.uniform(0.0, 0.15, N_PARTICLES)
    y = np.random.uniform(BOTTOM, TOP, N_PARTICLES)

    # History for entropy plot
    entropy_history = []
    time_history = []

    # Figure: left = particle box, right = entropy vs time
    fig, (ax_box, ax_entropy) = plt.subplots(1, 2, figsize=(10, 5))

    # Particle scatter (we'll update this)
    scat = ax_box.scatter(x, y, s=8, c='steelblue', alpha=0.8, edgecolors='none')
    ax_box.axvline(MID_X, color='gray', linestyle='--', linewidth=1, label='Left | Right')
    ax_box.set_xlim(LEFT_BOUND, RIGHT_BOUND)
    ax_box.set_ylim(BOTTOM, TOP)
    ax_box.set_aspect('equal')
    ax_box.set_xlabel('x')
    ax_box.set_ylabel('y')
    ax_box.set_title('Particle diffusion (Brownian motion)')
    ax_box.legend(loc='upper right')

    # Entropy plot (live)
    line_entropy, = ax_entropy.plot([], [], 'b-', linewidth=2)
    ax_entropy.set_xlim(0, 100)
    S_max = entropy(N_PARTICLES, N_PARTICLES // 2)  # max entropy at k ≈ N/2
    ax_entropy.set_ylim(0, S_max * 1.05)
    ax_entropy.set_xlabel('Time (steps)')
    ax_entropy.set_ylabel(r'Entropy $S = \ln(\Omega)$')
    ax_entropy.set_title(r'Statistical entropy $S = \ln(C(N,k))$')
    ax_entropy.grid(True, alpha=0.3)

    def step():
        nonlocal x, y
        # Brownian step
        dx = np.random.normal(0, STEP_SIZE, N_PARTICLES)
        dy = np.random.normal(0, STEP_SIZE, N_PARTICLES)
        x = np.clip(x + dx, LEFT_BOUND, RIGHT_BOUND)
        y = np.clip(y + dy, BOTTOM, TOP)

    def update(frame):
        step()
        k_left = np.sum(x < MID_X)
        S = entropy(N_PARTICLES, k_left)
        entropy_history.append(S)
        time_history.append(len(entropy_history))

        scat.set_offsets(np.column_stack((x, y)))
        line_entropy.set_data(time_history, entropy_history)
        # Expand x limit as time goes on
        if len(time_history) > 50:
            ax_entropy.set_xlim(0, max(100, len(time_history) * 1.05))
        return scat, line_entropy

    anim = FuncAnimation(
        fig, update, interval=int(DT * 1000), blit=True,
        save_count=0  # run indefinitely
    )
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    main()
