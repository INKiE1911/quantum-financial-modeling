import re

import numpy as np
from random_core import generate_wiener_increments

def simulate_brownian_motion(n_paths, n_steps, dt, seed=None):
    increments = generate_wiener_increments(n_paths, n_steps, dt, seed) # Generate Wiener increments for the given number of paths and steps.
    cumulative = np.cumsum(increments, axis=1) # Compute the cumulative sum of the increments to get the Brownian motion paths.
    zeros = np.zeros((n_paths, 1)) # Create an array of zeros to represent the starting point of the Brownian motion.
    paths = np.hstack((zeros, cumulative)) # Concatenate the zeros with the cumulative sums to get the full paths of the Brownian motion.
    return paths

def get_time_grid(n_steps, dt):
    return np.linspace(0,n_steps * dt, n_steps + 1) # Create a time grid from 0 to n_steps * dt with n_steps + 1 points.    


if __name__ == "__main__":

    print("=" * 50)
    print("LAYER 2 — VERIFICATION TESTS")
    print("=" * 50)

    # settings we will reuse across all tests
    N_PATHS = 10000
    N_STEPS = 252
    DT      = 1 / 252
    SEED    = 42

    paths     = simulate_brownian_motion(N_PATHS, N_STEPS, DT, SEED)
    time_grid = get_time_grid(N_STEPS, DT)

    # --- Test 1: shape should be (n_paths, n_steps + 1) ---
    print(f"\nTest 1 — Shape")
    print(f"  Expected : ({N_PATHS}, {N_STEPS + 1})")
    print(f"  Got      : {paths.shape}")

    # --- Test 2: every path must start at zero ---
    first_column     = paths[:, 0]            # grab the very first value of every path
    all_start_at_zero = np.all(first_column == 0)
    print(f"\nTest 2 — All paths start at zero")
    print(f"  Expected : True")
    print(f"  Got      : {all_start_at_zero}")

    # --- Test 3: time grid shape should match path length ---
    print(f"\nTest 3 — Time grid shape matches path length")
    print(f"  Expected : {N_STEPS + 1}")
    print(f"  Got      : {len(time_grid)}")

    # --- Test 4: time grid starts at 0 and ends at T = n_steps * dt ---
    T = N_STEPS * DT
    print(f"\nTest 4 — Time grid starts at 0 and ends at T=1.0")
    print(f"  Expected start : 0.0000")
    print(f"  Got start      : {time_grid[0]:.4f}")
    print(f"  Expected end   : {T:.4f}")
    print(f"  Got end        : {time_grid[-1]:.4f}")

    # --- Test 5: variance of W(t) should grow linearly with t ---
    # At each time step, compute variance across all paths
    # It should equal dt * step_number = t
    # We check three specific time points: 25%, 50%, 100% of the way through
    print(f"\nTest 5 — Variance grows linearly with time")
    for frac, label in [(0.25, "t=0.25"), (0.50, "t=0.50"), (1.00, "t=1.00")]:
        step     = int(frac * N_STEPS)           # which column to look at
        expected = frac * T                       # theoretical variance = t
        actual   = np.var(paths[:, step])         # empirical variance across paths
        print(f"  {label}  |  Expected var: {expected:.4f}  |  Got: {actual:.4f}")

    # --- Test 6: mean of W(t) should be near zero at all times ---
    # Brownian motion has no drift so the average path should hover near zero
    print(f"\nTest 6 — Mean stays near zero (no drift)")
    for frac, label in [(0.25, "t=0.25"), (0.50, "t=0.50"), (1.00, "t=1.00")]:
        step   = int(frac * N_STEPS)
        mean   = np.mean(paths[:, step])
        print(f"  {label}  |  Expected mean: ~0.0000  |  Got: {mean:.4f}")

    print("\n" + "=" * 50)
    print("All tests done. If numbers match, Layer 2 is working.")
    print("=" * 50)