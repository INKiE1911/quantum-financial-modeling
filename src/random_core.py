import numpy as np
import matplotlib.pyplot as plt

def generate_standard_normals(n_paths,n_steps,seed=None):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(size=(n_paths, n_steps)) # Generate standard normal random variables for the given number of paths and steps.

def generate_wiener_increments(n_paths,n_steps,dt,seed=None):
    epsilons = generate_standard_normals(n_paths, n_steps, seed) # Generate standard normal random variables.
    return epsilons * np.sqrt(dt) # Scale the standard normal random variables by the square root of the time step to get Wiener increments.

if __name__ == "__main__":

    print("=" * 50)
    print("LAYER 1 — VERIFICATION TESTS")
    print("=" * 50)

    # --- Test 1: does the shape come out right? ---
    result = generate_standard_normals(n_paths=100, n_steps=252, seed=42)
    print(f"\nTest 1 — Shape")
    print(f"  Expected : (100, 252)")
    print(f"  Got      : {result.shape}")

    # --- Test 2: is the mean close to zero? ---
    big = generate_standard_normals(n_paths=1000, n_steps=1000, seed=0)
    print(f"\nTest 2 — Mean (should be near 0)")
    print(f"  Expected : ~0.0000")
    print(f"  Got      :  {np.mean(big):.4f}")

    # --- Test 3: is the standard deviation close to 1? ---
    print(f"\nTest 3 — Std deviation (should be near 1)")
    print(f"  Expected : ~1.0000")
    print(f"  Got      :  {np.std(big):.4f}")

    # --- Test 4: same seed = same numbers every time? ---
    run1 = generate_standard_normals(n_paths=5, n_steps=3, seed=42)
    run2 = generate_standard_normals(n_paths=5, n_steps=3, seed=42)
    print(f"\nTest 4 — Reproducibility (same seed, should be True)")
    print(f"  Expected : True")
    print(f"  Got      : {np.array_equal(run1, run2)}")

    # --- Test 5: different seeds = different numbers? ---
    run3 = generate_standard_normals(n_paths=5, n_steps=3, seed=99)
    print(f"\nTest 5 — Different seeds (should be False)")
    print(f"  Expected : False")
    print(f"  Got      : {np.array_equal(run1, run3)}")

    # --- Test 6: is the variance of dW equal to dt? ---
    dt = 1/252
    dw = generate_wiener_increments(n_paths=1000, n_steps=1000, dt=dt, seed=0)
    print(f"\nTest 6 — Wiener variance (should match dt = 1/252)")
    print(f"  Expected : {dt:.6f}")
    print(f"  Got      : {np.var(dw):.6f}")

    print("\n" + "=" * 50)
    print("All tests done. If the numbers match, Layer 1 is working.")
    print("=" * 50)
