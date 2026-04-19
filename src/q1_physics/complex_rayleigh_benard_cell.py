import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.ndimage import convolve

# --- Simulation Parameters ---
nx, ny = 100, 40  # Grid resolution
aspect_ratio = nx / ny
dt = 0.01         # Time step
Ra = 5000.0       # Rayleigh Number (Higher = more complex cells)
Pr = 1.0          # Prandtl Number (Viscosity vs Thermal Diffusion)

# --- Physical Fields ---
# T: Temperature, u: Horizontal velocity, w: Vertical velocity
T = np.zeros((ny, nx))
u = np.zeros((ny, nx))
w = np.zeros((ny, nx))

# Initialize with a linear gradient + random noise (The Seed of Symmetry Breaking)
for y in range(ny):
    T[y, :] = (ny - y) / ny  # Hot at bottom (y=0 in array is top, so we invert)
T += np.random.normal(0, 0.05, (ny, nx)) 

# Laplacian kernel for 2D diffusion
K = np.array([[0, 1, 0],
              [1, -4, 1],
              [0, 1, 0]])

def get_laplacian(f):
    return convolve(f, K, mode='reflect')

def update(frame):
    global T, u, w
    
    # 1. Heat Equation: dT/dt + (u.grad)T = (1/Ra) * Laplacian(T)
    # Using a simplified advection and diffusion
    dT_diff = (1.0 / Ra) * get_laplacian(T)
    
    # Simplified advection (only for visualization of the pattern)
    # In a real fluid, this would be more complex (Navier-Stokes)
    grad_Tx, grad_Ty = np.gradient(T)
    dT_adv = -(u * grad_Tx + w * grad_Ty)
    
    T += (dT_diff + dT_adv) * dt
    
    # Boundary Conditions for Temperature (Fixed plates)
    T[-1, :] = 1.0  # Bottom Plate (Hot)
    T[0, :] = 0.0   # Top Plate (Cold)
    
    # 2. Buoyancy-driven Velocity (The engine of the cell)
    # Buoyancy force is proportional to T
    w += (T - np.mean(T)) * dt * 10
    
    # 3. Continuity / Friction (Simplified)
    # We apply a 'friction' term to keep the velocity from exploding
    # and a simple circulation logic: what goes up must come down
    w *= 0.95 
    u = -np.gradient(w, axis=1) * 2.0 # Mass conservation approximation
    
    # Update the visual
    img.set_array(T)
    return [img]

# --- Visualization ---
fig, ax = plt.subplots(figsize=(10, 5))
img = ax.imshow(T, cmap='RdBu_r', animated=True, origin='upper', extent=[0, aspect_ratio, 0, 1])
ax.set_title(f"Rayleigh-Bénard Convection (Ra={Ra})")
ax.set_xlabel("Width")
ax.set_ylabel("Height (Cold -> Hot)")
plt.colorbar(img, label="Temperature")

ani = FuncAnimation(fig, update, frames=200, interval=20, blit=True)
plt.show()