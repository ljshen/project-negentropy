# Q1: Thermodynamics & Dissipation

> **Goal:** Understanding the "Why" — why can ordered structures (and eventually life) exist in a universe that tends toward disorder?

---

## Key idea

The second law says closed systems tend toward maximum entropy (disorder). Life is highly ordered. The resolution: **living systems are open**. They maintain order by dissipating energy — exporting entropy to their surroundings. So the "cost" of local order is global entropy increase. Thermodynamically, life is a **dissipative structure**: a pattern that persists only while energy flows through it.

---

## One equation

**Statistical entropy** (Boltzmann):

\[
S = k_B \ln \Omega
\]

- \(S\) = entropy  
- \(k_B\) = Boltzmann constant  
- \(\Omega\) = number of microstates consistent with the observed macrostate  

In our simulation we use the dimensionless form \(S = \ln \Omega\), with \(\Omega = \binom{N}{k}\) = number of ways to put \(k\) particles on the left and \(N-k\) on the right. As particles diffuse, \(\Omega\) grows until it’s maximized at \(k \approx N/2\) — equilibrium.

---

## Link to sim

- **[`src/q1_physics/entropy_sim.py`](../../src/q1_physics/entropy_sim.py)** — Particle diffusion in a box: particles start on one side (low \(\Omega\), low \(S\)) and spread by Brownian motion. The plot shows \(S = \ln \binom{N}{k}\) increasing over time toward the maximum (equilibrium).

Run from project root:

```bash
python src/q1_physics/entropy_sim.py
```

---

*Next: Q2 (Prebiotic Chemistry) — what was in the soup before genes?*
