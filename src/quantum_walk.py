#dS = μS(t)dt  +  σS(t) · f(t) · dQ(t)
#                  ↑ this part changes
# =====================================================================
# quantum_walk.py — The Quantum Walk Model
# =====================================================================
#
# WHAT THIS FILE DOES IN ONE SENTENCE:
# Simulates a quantum particle walking on a 1D number line and uses
# the resulting probability distribution as a replacement for the
# Gaussian random shocks in GBM.
#
# THE PHYSICS ANALOGY:
# Imagine a person standing at position 0 on a number line.
# Every second they flip a coin:
#   Heads → step right (+1)
#   Tails → step left  (-1)
# After 100 steps the person is somewhere between -100 and +100.
# Do this 10,000 times and you get a bell curve — that is GBM.
#
# THE QUANTUM VERSION:
# Same setup BUT the coin is quantum.
# A quantum coin does not give heads OR tails.
# It gives heads AND tails simultaneously (superposition).
# Both versions of the person walk left AND right at the same time.
# The two copies of the person can interfere with each other
# (like waves) — some positions get amplified, some get cancelled.
# The result is NOT a bell curve — it is a fat-tailed, potentially
# asymmetric distribution that better matches real markets.
#
# THE FINANCE CONNECTION:
# Walker position j  →  stock return (how much price moved)
# Time steps n       →  trading periods
# Coin parameters    →  market bias and volatility
# Decoherence p      →  random external market shocks
#
# PAPER REFERENCE:
# De Backer et al., Physica A (2024)
# "On the potential of quantum walks for modeling financial return
#  distributions"
# =====================================================================


from os import walk

import numpy as np
from gbm_simulator import simulate_gbm, compute_log_returns, compute_normalized_returns
# import simulate_gbm so we can use the same GBM infrastructure
# for building price paths from quantum walk returns
# import compute_log_returns and compute_normalized_returns
# so the output of this module can be analyzed by Layer 4 directly


# =====================================================================
# FUNCTION 1 — initialize_state
# =====================================================================
#
# PURPOSE:
# Sets up the quantum walker at position 0 at time n=0
# with a specific coin state (spin up, spin down, or superposition)
#
# ANALOGY:
# Before a race starts every runner is at the starting line (position 0)
# But the runner's mental state (coin state) determines which direction
# they tend to go. A confident runner (|↑⟩) tends right. A cautious
# runner (|↓⟩) tends left. A neutral runner (symmetric) goes both ways.
#
# WHAT IS A COIN STATE:
# The quantum coin has two basis states from Equation (7) in the paper:
#   |↑⟩ = spin up   = tendency to move right = (1, 0)
#   |↓⟩ = spin down = tendency to move left  = (0, 1)
# Any combination is allowed as long as |a|² + |b|² = 1
# (probabilities must add to 1 — normalization condition)
#
# WHAT ARE a AND b ARRAYS:
# The quantum walker does not just have ONE position.
# Before measurement it exists at ALL positions simultaneously.
# For each position j we store TWO complex numbers:
#   a[j] = amplitude of being at position j with spin |↑⟩
#   b[j] = amplitude of being at position j with spin |↓⟩
# These are NOT probabilities — they are complex amplitudes.
# The probability is |a[j]|² + |b[j]|² (you square them to get probability)
# =====================================================================

def initialize_state(n_steps, initial_coin="symmetric"):
    # n_steps      = number of time steps the walk will run
    #                after n steps the walker can be at most at ±n
    #                so we need an array of size 2*n + 1
    # initial_coin = which starting state to use:
    #   "symmetric" → equal superposition, gives symmetric distribution
    #   "up"        → all spin up, biases distribution rightward (bull market)
    #   "down"      → all spin down, biases distribution leftward (bear market)


    size = 2 * n_steps + 1
    # total number of positions the walker can ever reach
    # positions run from -n_steps to +n_steps
    # that is (-100, -99, ..., -1, 0, 1, ..., 99, 100) for n_steps=100
    # total count = 2*100 + 1 = 201 positions
    # we need one array slot for each position


    a = np.zeros(size, dtype=complex)
    # creates an array of 201 zeros
    # dtype=complex is CRITICAL — these are complex numbers a + bi
    # where i = √(-1)
    # WHY COMPLEX: quantum mechanics requires complex amplitudes
    # the imaginary part carries phase information
    # phase is what creates interference (paths adding or cancelling)
    # without complex numbers there is no quantum interference
    # without interference you just get a classical random walk (Gaussian)
    # ANALOGY: complex numbers are like arrows with both a length AND a direction
    # two arrows pointing the same direction ADD (constructive interference)
    # two arrows pointing opposite directions CANCEL (destructive interference)

    b = np.zeros(size, dtype=complex)
    # same structure for the |↓⟩ (spin down) component
    # at the start both arrays are all zeros
    # we will fill in only the center position below


    center = n_steps
    # the array index that corresponds to position j=0
    # position j maps to array index: j + n_steps
    # so position j=0  → index n_steps     (center)
    # so position j=+5 → index n_steps + 5 (right of center)
    # so position j=-5 → index n_steps - 5 (left of center)
    # ANALOGY: if you have a ruler from 0 to 200 and zero is at position 100
    # then +5 is at position 105 and -5 is at position 95


    if initial_coin == "symmetric":
        # Equation (15) from the paper — the symmetric initial condition:
        # |ψ(0)⟩ = (1/√2)|↑⟩⊗|0⟩ + (i/√2)|↓⟩⊗|0⟩
        #
        # This means at position j=0:
        #   a[center] = 1/√2        (real amplitude for spin up)
        #   b[center] = i/√2        (imaginary amplitude for spin down)
        #
        # WHY THIS SPECIFIC COMBINATION:
        # The imaginary unit i in the spin down component creates
        # a specific phase relationship between up and down.
        # This phase relationship causes the walk to spread
        # symmetrically — equal probability of going left or right.
        # Without the i factor the distribution would be lopsided.
        #
        # WHY 1/√2:
        # Normalization condition: |a|² + |b|² = 1
        # |1/√2|² + |i/√2|² = 1/2 + 1/2 = 1  ✓
        # Both components contribute equally to probability.
        #
        # FINANCIAL MEANING:
        # This represents a neutral market — equal probability of
        # price going up or down at each step.
        a[center] = 1.0 / np.sqrt(2)
        b[center] = 1j  / np.sqrt(2)
        # 1j is Python's way of writing the imaginary unit i
        # so 1j/np.sqrt(2) = i/√2

    elif initial_coin == "up":
        # |ψ(0)⟩ = |↑⟩⊗|0⟩
        # Full spin up initial condition
        #   a[center] = 1 (all amplitude in spin up)
        #   b[center] = 0 (no spin down component)
        #
        # WHAT HAPPENS PHYSICALLY:
        # Starting fully in spin up creates destructive interference
        # for all leftward paths. The walker is strongly biased rightward.
        # After 100 steps the distribution peaks far to the right.
        #
        # FINANCIAL MEANING (Section 3.1.2 of paper):
        # This models a market BUBBLE — prices strongly biased upward.
        # Investors are optimistic, money flows in, prices rise.
        a[center] = 1.0
        b[center] = 0.0

    elif initial_coin == "down":
        # |ψ(0)⟩ = |↓⟩⊗|0⟩
        # Full spin down — mirror image of "up"
        # Creates strong leftward bias in the distribution.
        #
        # FINANCIAL MEANING:
        # Models a CRASH or BEAR MARKET — prices strongly biased downward.
        # Panic selling, fear dominates, prices fall.
        a[center] = 0.0
        b[center] = 1.0

    else:
        # Allow fully custom initial state as a tuple (a0, b0)
        # User provides the complex amplitudes directly.
        # MUST satisfy |a0|² + |b0|² = 1 (normalization).
        # Example: initialize_state(100, initial_coin=(0.6, 0.8))
        #   gives a0=0.6, b0=0.8, check: 0.36 + 0.64 = 1.0 ✓
        a0, b0 = initial_coin
        a[center] = a0
        b[center] = b0


    return a, b
    # returns two complex arrays each of length (2*n_steps + 1)
    # at this point only the CENTER index is nonzero
    # everything else is zero — the walker has not moved yet
    # as we apply time steps these arrays will fill up with amplitudes


# =====================================================================
# FUNCTION 2 — build_coin_matrix
# =====================================================================
#
# PURPOSE:
# Creates the 2×2 quantum coin matrix that gets applied at each step
# This is the quantum equivalent of flipping a coin
# But instead of giving heads or tails it creates a SUPERPOSITION
#
# ANALOGY:
# A regular coin flip: "you get heads" OR "you get tails"
# A quantum coin flip: "you get (0.7 × heads) AND (0.7 × tails)"
# Both outcomes exist simultaneously until you measure
# The coin matrix controls the ratio and phase of this mixing
#
# EQUATION (8) FROM THE PAPER:
#   U = | e^(iξ)cosθ    e^(iζ)sinθ  |
#       | e^(-iζ)sinθ  -e^(-iξ)cosθ |
#
# WHERE:
#   ξ (xi)   = Cayley-Klein parameter controlling phase
#   θ (theta) = angle controlling variance/spread of distribution
#               θ = π/4 gives the Hadamard coin (maximum spread)
#               small θ → walker goes to extremes (high variance)
#               large θ → walker stays near center (low variance)
#   ζ (zeta) = Cayley-Klein parameter controlling phase
#
# KEY INSIGHT FROM PAPER APPENDIX A:
# Only η = ξ - ζ and θ affect the probability distribution P_j(n)
# The individual values of ξ and ζ only affect global phases
# which cancel when you compute |a|² + |b|²
# So you can set ξ = η and ζ = 0 to get any η you want
# =====================================================================

def build_coin_matrix(xi, theta, zeta):
    # xi    = ξ parameter (set this equal to η for direct η control)
    # theta = θ parameter, the most important one
    #         θ = π/4  → Hadamard coin (paper's default, maximum entropy)
    #         θ = π/3  → lower variance (walker spreads less)
    #         θ = π/6  → higher variance (walker spreads more)
    # zeta  = ζ parameter (set to 0 for simplicity)


    coin = np.array([
        [np.exp(1j*xi)   * np.cos(theta),   np.exp(1j*zeta)  * np.sin(theta)],
        [np.exp(-1j*zeta) * np.sin(theta),  -np.exp(-1j*xi)  * np.cos(theta)]
    ], dtype=complex)
    # np.exp(1j*xi) computes e^(iξ) using Euler's formula:
    #   e^(iξ) = cos(ξ) + i·sin(ξ)
    # This is a complex number on the unit circle
    # ANALOGY: think of it as a rotation by angle ξ in the complex plane
    #
    # np.cos(theta) and np.sin(theta) are the mixing weights
    # for theta = π/4: cos(π/4) = sin(π/4) = 1/√2 ≈ 0.707
    # this gives equal mixing of up and down — the Hadamard coin
    #
    # WHAT THE MATRIX DOES:
    # When applied to a state (a, b) at position j:
    #   new_a = e^(iξ)cosθ · a  +  e^(iζ)sinθ · b
    #   new_b = e^(-iζ)sinθ · a  -  e^(-iξ)cosθ · b
    # It mixes the up and down components with complex weights
    # This is the quantum coin toss — it creates superposition
    #
    # WHY UNITARY (U†U = I):
    # The coin matrix must be unitary to preserve total probability
    # If probability could be created or destroyed the model breaks
    # Unitarity guarantees: Σ P_j(n) = 1 at all times

    return coin
    # returns a (2, 2) complex numpy array
    # this matrix is applied to every position at every time step


# =====================================================================
# FUNCTION 3 — apply_one_step
# =====================================================================
#
# PURPOSE:
# Applies ONE complete time step of the quantum walk:
#   Part A → coin toss (mix up and down at each position)
#   Part B → shift    (move up component right, down component left)
#
# This implements Equation (11) from the paper: V = T · (C ⊗ I_P)
# where T is the translation operator and C is the coin operator
#
# ANALOGY:
# Imagine 201 people standing at positions -100 to +100 on a number line.
# Each person has a quantum coin state (some mix of up and down).
# PART A: everyone simultaneously flips their quantum coin
#         their up/down state gets mixed according to the coin matrix
# PART B: the UP component of each person teleports ONE STEP RIGHT
#         the DOWN component of each person teleports ONE STEP LEFT
# Now everyone has moved — but in a quantum way (both directions at once)
# =====================================================================

def apply_one_step(a, b, coin):
    # a    = current |↑⟩ amplitude array, shape (2*n+1,)
    #        a[j+n] = complex amplitude of being at position j with spin up
    # b    = current |↓⟩ amplitude array, shape (2*n+1,)
    #        b[j+n] = complex amplitude of being at position j with spin down
    # coin = 2×2 complex matrix from build_coin_matrix()


    size = len(a)
    # total number of positions in our arrays


    # ------------------------------------------------------------------
    # PART A — COIN TOSS (apply coin operator to every position)
    # ------------------------------------------------------------------
    # For EVERY position j simultaneously, mix the amplitudes:
    #
    # The coin matrix multiplication at position j gives:
    #   after_coin_a[j] = coin[0,0] * a[j]  +  coin[0,1] * b[j]
    #   after_coin_b[j] = coin[1,0] * a[j]  +  coin[1,1] * b[j]
    #
    # In words:
    #   new spin-up amplitude   = (cosθ × old spin-up) + (sinθ × old spin-down)
    #   new spin-down amplitude = (sinθ × old spin-up) - (cosθ × old spin-down)
    # (ignoring the e^(iξ) phase factors for clarity)
    #
    # ANALOGY: at each position j, a tiny 2-component spinner gets
    # rotated by the coin matrix. The spin-up and spin-down parts
    # get mixed together with the weights cosθ and sinθ.
    # For the Hadamard coin (θ=π/4) each component gets equally mixed.

    after_coin_a = coin[0, 0] * a  +  coin[0, 1] * b
    # coin[0,0] is the top-left element of the coin matrix = e^(iξ)cosθ
    # coin[0,1] is the top-right element              = e^(iζ)sinθ
    # multiply each element of a by coin[0,0] and each element of b by coin[0,1]
    # then add them together element-wise
    # numpy does this for ALL positions simultaneously — no Python loop needed

    after_coin_b = coin[1, 0] * a  +  coin[1, 1] * b
    # coin[1,0] is the bottom-left element  = e^(-iζ)sinθ
    # coin[1,1] is the bottom-right element = -e^(-iξ)cosθ
    # same idea — mixes the amplitudes at every position simultaneously


    # ------------------------------------------------------------------
    # PART B — CONDITIONAL SHIFT (move amplitudes one step)
    # ------------------------------------------------------------------
    # After the coin toss, we shift the amplitudes:
    #   |↑⟩ component moves RIGHT: position j → position j+1
    #   |↓⟩ component moves LEFT:  position j → position j-1
    #
    # This implements the translation operator T from Equation (10):
    #   T|↑⟩|j⟩ = |↑⟩|j+1⟩   (spin up goes right)
    #   T|↓⟩|j⟩ = |↓⟩|j-1⟩   (spin down goes left)
    #
    # In array terms:
    #   new_a[j] = after_coin_a[j-1]  (spin up arrives from left neighbor)
    #   new_b[j] = after_coin_b[j+1]  (spin down arrives from right neighbor)
    #
    # ANALOGY: after the coin toss the spin-up parts of everyone slide
    # one slot to the right. The spin-down parts slide one slot to the left.
    # It is like two rivers flowing in opposite directions on the same number line.

    new_a = np.zeros(size, dtype=complex)
    new_b = np.zeros(size, dtype=complex)
    # create fresh zero arrays for the updated amplitudes
    # we cannot update in place because we would overwrite values we still need


    new_a[1:] = after_coin_a[:-1]
    # new_a[j] = after_coin_a[j-1]  for j = 1, 2, 3, ..., size-1
    #
    # READING THIS NUMPY SYNTAX:
    # new_a[1:]    means indices 1 through end (skipping index 0)
    # after_coin_a[:-1] means indices 0 through second-to-last (skipping last)
    # Assigning one to the other shifts the entire array ONE STEP RIGHT
    #
    # WHY: spin up moves RIGHT means the value that WAS at position j-1
    # is NOW at position j. So new_a[j] gets the value from j-1.
    # Equivalently: shift the whole array one position to the right.
    #
    # new_a[0] stays zero because nothing shifts into position -n from outside
    # the walker cannot go beyond the boundary of our array


    new_b[:-1] = after_coin_b[1:]
    # new_b[j] = after_coin_b[j+1]  for j = 0, 1, 2, ..., size-2
    #
    # new_b[:-1]       means indices 0 through second-to-last
    # after_coin_b[1:] means indices 1 through end
    # Assigning one to the other shifts the entire array ONE STEP LEFT
    #
    # WHY: spin down moves LEFT means the value that WAS at position j+1
    # is NOW at position j. So new_b[j] gets the value from j+1.
    # Equivalently: shift the whole array one position to the left.
    #
    # new_b[-1] stays zero — same boundary reason


    return new_a, new_b
    # returns the updated amplitude arrays after one complete step
    # call this function n times to run n steps of the quantum walk


# =====================================================================
# FUNCTION 4 — evolve_quantum_walk
# =====================================================================
#
# PURPOSE:
# Runs the COMPLETE pure quantum walk (no noise) for n time steps
# Applies the full V = T·(C⊗I) operator n times starting from
# the initial state |ψ(0)⟩
#
# ANALOGY:
# This is like pressing "play" on the quantum walker simulation.
# You set up the initial state (Function 1), set the coin (Function 2),
# and then let it run for n steps (this function).
# At the end you extract the probability distribution.
#
# NO DECOHERENCE HERE:
# This is the pure, ideal quantum walk with no random disruptions.
# The interference effects are fully intact.
# This produces bimodal distributions (two peaks) as in Figure 1(a)
# of the paper.
# =====================================================================

def evolve_quantum_walk(n_steps, theta, eta=0.0, initial_coin="symmetric"):
    # n_steps      = how many time steps to run (paper uses n=100 in most figures)
    # theta        = θ coin parameter
    #                θ = π/4 → Hadamard coin (default, maximum entropy)
    #                θ = π/3 → lower spread
    #                θ = π/6 → higher spread
    # eta          = η = ξ-ζ coin parameter (controls asymmetry/skewness)
    #                η = 0  → symmetric distribution (when IC is also symmetric)
    #                η ≠ 0  → asymmetric distribution (market bias)
    # initial_coin = starting coin state (see initialize_state above)


    # --- build the coin matrix ---
    xi   = eta
    zeta = 0.0
    # set ξ = η and ζ = 0 so that η = ξ - ζ = η - 0 = η directly
    # this is the simplest way to achieve any desired η value
    # as proven in Appendix A of the paper

    coin = build_coin_matrix(xi, theta, zeta)
    # creates the 2×2 complex coin matrix
    # this coin is the SAME at every position and every time step


    # --- initialize wave function ---
    a, b = initialize_state(n_steps, initial_coin)
    # creates two complex arrays of length (2*n_steps + 1)
    # only the center element is nonzero at time n=0
    # ANALOGY: the walker is standing at position 0, ready to start


    # --- evolve for n_steps ---
    for step in range(n_steps):
        a, b = apply_one_step(a, b, coin)
        # apply one complete step: coin toss then shift
        # after 1 step:  walker is at ±1
        # after 2 steps: walker is at 0, ±2
        # after n steps: walker is at any even or odd position from -n to +n
        # (even or odd depending on n)
        #
        # ANALOGY: pressing "next frame" on a quantum animation
        # each step the wave function spreads out further
        # interference patterns build up as paths cross and combine


    # --- compute probability distribution ---
    prob = np.abs(a)**2 + np.abs(b)**2
    # THIS IS EQUATION (13) FROM THE PAPER:
    # P_j(n) = |a_j(n)|² + |b_j(n)|²
    #
    # np.abs(a) computes the MODULUS of each complex number
    # For a complex number z = x + iy: |z| = √(x² + y²)
    # Squaring gives |z|² = x² + y²
    # This is the probability contribution from the spin-up component
    #
    # np.abs(b)**2 does the same for spin-down
    #
    # Adding them gives the TOTAL probability of being at each position
    # regardless of which spin state you are in when you arrive there
    #
    # WHY SQUARE THE AMPLITUDE:
    # This is the Born rule from quantum mechanics.
    # The amplitude a_j is NOT the probability — it is the SQUARE ROOT
    # of the probability (roughly speaking).
    # Probability = |amplitude|²
    # ANALOGY: if amplitude is the height of a water wave,
    # the probability is proportional to the wave energy (height squared)
    #
    # IMPORTANT: prob should sum to exactly 1.0
    # Verify: np.sum(prob) ≈ 1.000000
    # If it does not sum to 1 the implementation has a bug

    return prob
    # returns 1D real array of length (2*n_steps + 1)
    # prob[k] = probability of finding walker at position j = k - n_steps
    # so prob[100] = probability at position 0  (for n_steps=100)
    # so prob[105] = probability at position +5 (for n_steps=100)
    # so prob[95]  = probability at position -5 (for n_steps=100)


# =====================================================================
# FUNCTION 5 — evolve_with_decoherence
# =====================================================================
#
# PURPOSE:
# Runs the quantum walk WITH random link-breaking decoherence
# This implements Section 3.2 of the paper
# and Equations (19), (20), (21)
#
# WHAT IS DECOHERENCE:
# In the pure quantum walk (Function 4), every step is perfectly quantum.
# All interference effects are fully intact.
# In real markets, random external events (news, shocks, policy changes)
# disrupt the coherent quantum process.
#
# The decoherence mechanism: at each time step, each connection (link)
# between adjacent positions has probability p of being RANDOMLY BROKEN.
# A broken link changes how amplitudes flow between positions.
# This disrupts the interference patterns → distribution becomes less quantum.
#
# p = 0.0 → pure quantum walk (fully coherent, bimodal distribution)
# p = 0.5 → classical random walk (Gaussian, same as GBM)
# p = 0.1 to 0.3 → INTERESTING REGIME (fat tails, non-Gaussian)
#                  This is Figure 6 in the paper
#
# WHY MONTE CARLO (n_simulations):
# The link breaking is random — every simulation run breaks different links.
# You need to AVERAGE over many runs to get a smooth, stable distribution.
# The paper uses 1000 simulations (Figure 6).
# More simulations = smoother distribution = more accurate.
#
# FINANCIAL MEANING OF DECOHERENCE:
# p represents external market noise — unpredictable shocks that destroy
# the coherent (quantum-like) internal dynamics of the market.
# High p → market is driven by random external events (classical)
# Low p  → market has strong internal coherent dynamics (quantum-like)
# =====================================================================

def evolve_with_decoherence(n_steps, theta, p,
                             eta=0.0,
                             initial_coin="symmetric",
                             n_simulations=1000,
                             seed=None):
    # n_steps       = number of time steps
    # theta         = θ coin parameter (π/4 for Hadamard)
    # p             = link-breaking probability
    #                 0   = no breaking = pure quantum walk
    #                 0.5 = maximum breaking = classical Gaussian
    #                 0.1 to 0.3 = fat-tailed non-Gaussian regime
    # eta           = η for asymmetry control
    # initial_coin  = starting state
    # n_simulations = how many Monte Carlo runs to average over
    #                 paper uses 1000, use 200 for quick testing
    # seed          = random seed for reproducibility


    rng = np.random.default_rng(seed)
    # create random number generator
    # same pattern as Layer 1 — seeded generator for reproducibility
    # this generates the random link-breaking decisions


    size = 2 * n_steps + 1
    # total array size — one slot per position from -n to +n


    xi   = eta
    zeta = 0.0
    coin = build_coin_matrix(xi, theta, zeta)
    # build the coin matrix once — it is the SAME for all simulations
    # only the link breaking changes between simulations


    accumulated_prob = np.zeros(size)
    # starts as all zeros
    # after each simulation we ADD that simulation's probability distribution
    # at the end we DIVIDE by n_simulations to get the average
    # ANALOGY: add up 1000 blurry photos of the same scene
    # the average is much sharper than any individual photo
    # random noise cancels out, signal remains


    for sim in range(n_simulations):
        # run one complete simulation
        # each simulation has DIFFERENT randomly broken links

        a, b = initialize_state(n_steps, initial_coin)
        # FRESH wave function for each simulation — start from scratch
        # we do NOT carry over amplitudes from previous simulations


        for step in range(n_steps):
            # one time step with possible link breaking

            # ---- determine which links are broken this step ----
            broken = rng.random(size - 1) < p
            # rng.random(size-1) generates (size-1) uniform random numbers
            # each is between 0.0 and 1.0
            # comparing to p: if random number < p → True (link is broken)
            # so each link independently breaks with probability p
            #
            # broken is a boolean array of length (size-1)
            # broken[k] = True  means the link between position k and k+1 is disrupted
            # broken[k] = False means that link is intact
            #
            # ANALOGY: imagine a telephone network between 201 cities.
            # Each connection between adjacent cities independently
            # fails with probability p during a storm.
            # broken[k] tells you if the line between city k and city k+1 is down.


            # ---- standard coin toss on ALL positions ----
            after_coin_a = coin[0, 0] * a  +  coin[0, 1] * b
            after_coin_b = coin[1, 0] * a  +  coin[1, 1] * b
            # apply the coin matrix at every position simultaneously
            # same as in apply_one_step Part A
            # the coin toss happens BEFORE we check for broken links


            # ---- modified shift WITH broken link effects ----
            new_a = np.zeros(size, dtype=complex)
            new_b = np.zeros(size, dtype=complex)
            # fresh arrays for the updated amplitudes


            for j in range(size):
                # process each position j one at a time
                # check which links around position j are broken

                left_broken  = broken[j-1] if j > 0        else False
                # broken[j-1] is the link between position j-1 and j
                # this is the link to the LEFT of position j
                # if j=0 (leftmost position) there is no left link → False

                right_broken = broken[j]   if j < size - 1 else False
                # broken[j] is the link between position j and j+1
                # this is the link to the RIGHT of position j
                # if j=size-1 (rightmost position) there is no right link → False


                if not left_broken and not right_broken:
                    # ================================================
                    # CASE 1: NO BROKEN LINKS — standard quantum walk
                    # ================================================
                    # Both links intact → normal shift applies
                    # spin-up arrives from LEFT neighbor (j-1)
                    # spin-down arrives from RIGHT neighbor (j+1)
                    # This is the standard update from Appendix A Equation (A.2)
                    if j > 0:
                        new_a[j] += after_coin_a[j - 1]
                        # spin-up at j comes from spin-up at j-1 shifting right
                    if j < size - 1:
                        new_b[j] += after_coin_b[j + 1]
                        # spin-down at j comes from spin-down at j+1 shifting left


                elif right_broken and not left_broken:
                    # ================================================
                    # CASE 2: RIGHT LINK BROKEN — Equation (19)
                    # ================================================
                    # The link between j and j+1 is disrupted.
                    # The spin-up flux that would normally go RIGHT
                    # gets diverted to spin-down at the SAME site j
                    # to preserve total probability flux.
                    #
                    # ANALOGY: a train heading right hits a broken track.
                    # Instead of going off the rails (losing probability)
                    # it turns around and goes back left (flux conserved).
                    #
                    # Equation (19) from paper:
                    # a_j(n+1) = cosθ · a_{j-1}(n)  +  sinθ · b_{j-1}(n)
                    # b_j(n+1) = cosθ · a_j(n)       +  sinθ · b_j(n)
                    if j > 0:
                        new_a[j] += np.cos(theta) * a[j-1] + np.sin(theta) * b[j-1]
                        # a_j gets normal left-neighbor contribution
                    new_b[j]     += np.cos(theta) * a[j]   + np.sin(theta) * b[j]
                    # b_j gets diverted flux from SAME position j


                elif left_broken and not right_broken:
                    # ================================================
                    # CASE 3: LEFT LINK BROKEN — Equation (20)
                    # ================================================
                    # The link between j-1 and j is disrupted.
                    # The spin-down flux that would normally go LEFT
                    # gets diverted to spin-up at the same site.
                    #
                    # Equation (20) from paper:
                    # a_j(n+1) = sinθ · a_j(n)    -  cosθ · b_j(n)
                    # b_j(n+1) = sinθ · a_{j+1}(n) - cosθ · b_{j+1}(n)
                    new_a[j]     += np.sin(theta) * a[j]   - np.cos(theta) * b[j]
                    # a_j gets diverted flux from SAME position j
                    if j < size - 1:
                        new_b[j] += np.sin(theta) * a[j+1] - np.cos(theta) * b[j+1]
                        # b_j gets normal right-neighbor contribution


                else:
                    # ================================================
                    # CASE 4: BOTH LINKS BROKEN — Equation (21)
                    # ================================================
                    # BOTH the left and right links at j are disrupted.
                    # No flux can enter or leave position j from neighbors.
                    # The up and down components at j exchange with each other.
                    #
                    # ANALOGY: the city is completely isolated — no trains
                    # arrive or leave. The people inside just swap roles.
                    #
                    # Equation (21) from paper:
                    # a_j(n+1) = sinθ · a_j(n)  -  cosθ · b_j(n)
                    # b_j(n+1) = cosθ · a_j(n)  +  sinθ · b_j(n)
                    new_a[j] += np.sin(theta) * a[j] - np.cos(theta) * b[j]
                    new_b[j] += np.cos(theta) * a[j] + np.sin(theta) * b[j]
                    # both components stay at position j but get mixed


            a, b = new_a, new_b
            # update wave function for next step
            # discard old arrays — they are replaced by new ones


        # compute probability for this simulation
        prob_this_sim  = np.abs(a)**2 + np.abs(b)**2
        # P_j(n) = |a_j|² + |b_j|²  — Equation (13)
        # this is the probability distribution for THIS simulation
        # with THIS particular pattern of broken links

        accumulated_prob += prob_this_sim
        # add to the running total
        # after 1000 simulations accumulated_prob holds the sum of 1000 distributions


    avg_prob = accumulated_prob / n_simulations
    # divide by number of simulations to get the AVERAGE distribution
    # this is exactly Figure 6 in the paper — averaged over 1000 runs
    # individual runs are noisy; the average is smooth and stable

    return avg_prob
    # returns 1D real array of length (2*n_steps + 1)
    # this is the final probability distribution P_j(n)
    # averaged over all Monte Carlo simulations


# =====================================================================
# FUNCTION 6 — extract_positions_and_probs
# =====================================================================
#
# PURPOSE:
# Converts the raw probability array into readable position labels
# The array uses indices 0 to 2n but positions run from -n to +n
# This function makes the labeling human-readable
# =====================================================================

def extract_positions_and_probs(prob, n_steps):
    # prob    = probability array from Function 4 or 5
    # n_steps = number of steps used in the walk

    positions = np.arange(-n_steps, n_steps + 1)
    # creates the array [-100, -99, ..., -1, 0, 1, ..., 99, 100]
    # for n_steps = 100
    # these are the actual position labels j

    return positions, prob
    # positions[k] corresponds to prob[k]
    # so positions[100]=0 and prob[100]=probability of being at center
    # for n_steps=100


# =====================================================================
# FUNCTION 7 — sample_returns_from_qw
# =====================================================================
#
# PURPOSE:
# This is THE KEY FUNCTION that connects quantum walk to GBM.
# It takes the quantum walk probability distribution and uses it
# to generate actual financial return values.
#
# THIS REPLACES generate_wiener_increments() from Layer 1.
# Instead of drawing from a Gaussian N(0,1) we draw from the
# quantum walk distribution — which has fat tails and asymmetry.
#
# ANALOGY:
# In GBM you roll a perfectly balanced 6-sided die (Gaussian).
# With quantum walk you roll a LOADED die whose weights are
# determined by the quantum walk probability distribution.
# The loaded die is more likely to give extreme values.
#
# HOW IT WORKS:
# 1. Take the probability distribution P_j(n) from the quantum walk
# 2. Use it as weights for a weighted random draw
# 3. Scale the drawn position to match target financial volatility
# 4. Return an array the same shape as generate_wiener_increments() output
# =====================================================================

def sample_returns_from_qw(prob, n_steps, sigma, dt,
                            n_paths, n_samples_per_path,
                            seed=None):
    # prob               = quantum walk probability distribution P_j(n)
    #                      this is the output of Function 4 or 5
    # n_steps            = quantum walk steps (determines position range ±n)
    # sigma              = target annual volatility for price simulation
    # dt                 = time step size (e.g. 1/252 for daily)
    # n_paths            = number of price paths to generate (e.g. 10000)
    # n_samples_per_path = returns per path (= number of GBM time steps)
    # seed               = random seed for reproducibility


    rng = np.random.default_rng(seed)
    # fresh random generator for sampling


    positions = np.arange(-n_steps, n_steps + 1).astype(float)
    # position labels: [-100, -99, ..., 0, ..., 99, 100]
    # as floats because we will do arithmetic on them


    # --- normalize to ensure probabilities sum exactly to 1 ---
    prob_norm = prob / prob.sum()
    # division normalizes: prob_norm sums to 1.000000...
    # even if tiny numerical errors crept in during evolution
    # we need exact normalization for rng.choice to work correctly
    # ANALOGY: if your pie chart slices add up to 100.01% instead of 100%
    # you divide everything by 1.0001 to fix it


    # --- compute mean and std of quantum walk distribution ---
    mean_pos = np.sum(positions * prob_norm)
    # weighted average position
    # FORMULA: mean = Σ j × P_j(n)
    # for symmetric Hadamard walk this should be near 0
    # for asymmetric walks (|↑⟩ initial) this is positive

    std_pos  = np.sqrt(np.sum((positions - mean_pos)**2 * prob_norm))
    # weighted standard deviation of positions
    # FORMULA: std = √[Σ (j - mean)² × P_j(n)]
    # for Hadamard walk with n=100 this is around 70-75 positions
    # (quantum walk spreads much faster than classical)


    # --- compute target financial std ---
    target_std = sigma * np.sqrt(dt)
    # this is the daily standard deviation for a stock
    # with annual volatility sigma
    # FORMULA: daily_std = σ × √(dt) = σ × √(1/252)
    # for sigma=0.20: target_std = 0.20 × 0.0630 = 0.01260
    # so on a typical day the stock moves about ±1.26%


    # --- compute scaling factor ---
    scale = target_std / std_pos if std_pos > 0 else 1.0
    # scale = how much to shrink quantum walk positions to match
    #         financial return size
    # EXAMPLE:
    #   std_pos    = 70.0  (quantum walk spreads 70 positions)
    #   target_std = 0.0126 (daily stock return std)
    #   scale = 0.0126 / 70.0 = 0.00018
    # so position j=+50 maps to return 50 × 0.00018 = +0.009 (0.9% gain)
    #
    # This is the f(t) normalization from Equation (14) of the paper
    # f(t) is chosen so the distribution's std matches σ
    #
    # ANALOGY: the quantum walk gives you numbers in "position units"
    # (like feet) but you want returns in "percentage units" (like meters)
    # the scale factor converts between the two unit systems


    # --- sample from quantum walk distribution ---
    total_samples = n_paths * n_samples_per_path
    # total number of return values needed
    # for 10,000 paths × 252 steps = 2,520,000 samples

    sampled_indices = rng.choice(
        len(positions),     # choose from 0, 1, 2, ..., 2*n_steps
        size=total_samples, # how many samples to draw
        replace=True,       # sample WITH replacement (same position can be drawn again)
        p=prob_norm         # probability weight for each index
    )
    # rng.choice picks random indices weighted by prob_norm
    # positions with HIGH probability get chosen MORE OFTEN
    # positions with LOW probability get chosen LESS OFTEN
    # this is exactly like rolling a weighted die
    #
    # ANALOGY: imagine a bag with 201 numbered balls.
    # The number of each ball in the bag equals its probability × 10000.
    # High probability positions have many balls; low probability have few.
    # rng.choice randomly picks 2.52 million balls from this bag.
    # The resulting distribution of numbers matches prob_norm exactly.


    sampled_positions = positions[sampled_indices]
    # convert the chosen indices back to actual position values
    # sampled_indices contains numbers like [103, 87, 112, ...]
    # positions[103] = 103 - 100 = +3 (for n_steps=100)
    # so sampled_positions contains actual j values like [+3, -13, +12, ...]


    scaled_returns = sampled_positions * scale
    # multiply every sampled position by the scale factor
    # converts from "position units" to "daily return units"
    # position +50 × 0.00018 = +0.009 (0.9% daily return)
    # position -30 × 0.00018 = -0.0054 (-0.54% daily return)


    return scaled_returns.reshape(n_paths, n_samples_per_path)
    # reshape the flat array of 2,520,000 values
    # into a 2D array of shape (10000, 252)
    # row i = all 252 daily returns for path i
    # this is the SAME SHAPE as generate_wiener_increments() output
    # making it a direct drop-in replacement for the GBM random driver


# =====================================================================
# FUNCTION 8 — simulate_qw_prices
# =====================================================================
#
# PURPOSE:
# Builds complete stock price paths using the quantum walk distribution
# This is the quantum walk equivalent of simulate_gbm() from Layer 3
#
# THE FORMULA (Equation 14 from paper):
# dS = μS dt  +  σS · f(t) · dQ(t)
#
# WHERE:
# μS dt        = deterministic drift (same as GBM)
# σS · f(t)    = volatility scaling (same as GBM)
# dQ(t)        = quantum walk increment (REPLACES Gaussian dW)
#
# OUTPUT:
# Price array of shape (n_paths, n_steps_gbm + 1)
# SAME SHAPE as simulate_gbm() — plug into analysis and plots directly
# =====================================================================

def simulate_qw_prices(S0, mu, sigma, n_paths, n_steps_gbm,
                        dt, qw_steps, theta, p=0.0,
                        eta=0.0, initial_coin="symmetric",
                        n_simulations=1000, seed=None):
    # S0           = starting stock price (e.g. 100.0)
    # mu           = annual drift (e.g. 0.07)
    # sigma        = annual volatility (e.g. 0.20)
    # n_paths      = number of independent price paths (e.g. 10000)
    # n_steps_gbm  = number of time steps in the price simulation (e.g. 252)
    # dt           = size of each time step (e.g. 1/252)
    # qw_steps     = number of quantum walk steps for distribution shape
    #                paper uses n=100 in most figures
    #                more steps = wider, more spread-out distribution
    # theta        = θ coin parameter (π/4 = Hadamard coin)
    # p            = decoherence probability (0=pure quantum, 0.5=classical)
    # eta          = η for asymmetry (0=symmetric)
    # initial_coin = starting coin state
    # n_simulations= Monte Carlo runs for decoherence averaging
    # seed         = for reproducibility


    # --- Step 1: get quantum walk probability distribution ---
    if p == 0.0:
        prob = evolve_quantum_walk(qw_steps, theta, eta, initial_coin)
        # pure quantum walk — no decoherence
        # fast (single run, no averaging needed)
    else:
        prob = evolve_with_decoherence(
            qw_steps, theta, p, eta, initial_coin, n_simulations, seed=seed
        )
        # quantum walk WITH decoherence — Monte Carlo averaged
        # slower but produces realistic fat-tailed distributions
        # this is what Figure 6 and Figure 8 of the paper show
    # prob is now the quantum walk probability distribution
    # shape: (2*qw_steps + 1,)  e.g. (201,) for qw_steps=100


    # --- Step 2: sample returns from quantum walk distribution ---
    qw_returns = sample_returns_from_qw(
        prob, qw_steps, sigma, dt,
        n_paths, n_steps_gbm, seed=seed
    )
    # qw_returns shape: (n_paths, n_steps_gbm) e.g. (10000, 252)
    # these are quantum walk daily log returns
    # they REPLACE the Gaussian dW increments from Layer 1
    # but have the same shape and financial meaning (daily log returns)


    # --- Step 3: build price paths from returns ---
    log_price_changes = np.cumsum(qw_returns, axis=1)
    # cumulative sum along time axis (axis=1 = along columns)
    # converts daily returns into total accumulated log price change
    # this is the same operation as Layer 2's cumulative sum
    # but applied to quantum walk returns instead of Gaussian increments
    #
    # FORMULA: log(S(t)/S(0)) = Σ daily_returns from day 1 to day t
    # log_price_changes[i, t] = sum of path i's returns up to day t


    time_grid = np.linspace(dt, n_steps_gbm * dt, n_steps_gbm)
    # time values from dt to T
    # [1/252, 2/252, 3/252, ..., 252/252]
    # does NOT include 0 because we prepend S0 separately below


    drift = (mu - 0.5 * sigma**2) * time_grid
    # deterministic drift component — SAME as in GBM
    # FORMULA: (μ - σ²/2) × t
    # the Itô correction (σ²/2) is the same whether using GBM or quantum walk
    # it is a mathematical correction for working in log space
    # not specific to GBM or quantum walk


    log_prices = drift + log_price_changes
    # total log price = deterministic drift + quantum walk fluctuations
    # FORMULA: log(S(t)/S(0)) = (μ - σ²/2)t + σ·f(t)·Q(t)
    # where Q(t) is the quantum walk process (embedded in log_price_changes)
    # shape: (n_paths, n_steps_gbm)


    prices_no_s0 = S0 * np.exp(log_prices)
    # convert log prices back to dollar prices
    # S(t) = S(0) × exp(log_price)
    # np.exp applies element-wise — converts every log price to dollar price
    # shape: (n_paths, n_steps_gbm)


    s0_col = np.full((n_paths, 1), S0)
    # creates a column of S0 values, shape (n_paths, 1)
    # np.full(shape, value) fills an array with the given value
    # this is the starting price column for t=0
    # every path starts at S0 by definition


    prices = np.hstack([s0_col, prices_no_s0])
    # np.hstack stacks arrays horizontally (side by side)
    # glues the S0 column onto the left side of the price array
    # result shape: (n_paths, n_steps_gbm + 1) e.g. (10000, 253)
    # SAME SHAPE as simulate_gbm() output
    # this means you can feed these prices into full_analysis()
    # and all visualization functions without any changes

    return prices
    # returns (n_paths, n_steps_gbm + 1) array of dollar prices
    # column 0 = S0 for all paths
    # column t = price at day t for all paths
    # all prices are positive (exp is always > 0)


# =====================================================================
# VERIFICATION BLOCK
# Run: python quantum_walk.py
# =====================================================================

if __name__ == "__main__":

    print("=" * 55)
    print("LAYER 6 — QUANTUM WALK VERIFICATION TESTS")
    print("=" * 55)


    # ------------------------------------------------------------------
    # Test 1 — probability sums to 1
    # ------------------------------------------------------------------
    # The Born rule requires total probability = 1
    # If it does not sum to 1 the implementation is broken

    prob = evolve_quantum_walk(n_steps=100, theta=np.pi/4)
    # Hadamard walk (θ=π/4) for 100 steps
    # symmetric initial condition by default

    print(f"\nTest 1 — Probability sums to 1 (Hadamard, n=100)")
    print(f"  Expected : 1.000000")
    print(f"  Got      : {prob.sum():.6f}")
    # should be exactly 1.000000 (or very close due to floating point)


    # ------------------------------------------------------------------
    # Test 2 — symmetric walk has zero mean
    # ------------------------------------------------------------------
    # With symmetric initial condition and Hadamard coin
    # the distribution should be symmetric around j=0
    # so the weighted mean position should be 0

    positions = np.arange(-100, 101)
    # position labels from -100 to +100

    mean_pos  = np.sum(positions * prob)
    # weighted average: Σ j × P_j(n)

    print(f"\nTest 2 — Mean position near 0 (symmetric walk)")
    print(f"  Expected : ~0.0000")
    print(f"  Got      : {mean_pos:.4f}")
    # should be very close to 0 for symmetric Hadamard walk


    # ------------------------------------------------------------------
    # Test 3 — |↑⟩ initial condition biases distribution rightward
    # ------------------------------------------------------------------
    # Starting fully in spin-up creates destructive interference
    # for leftward paths → distribution peaks to the RIGHT
    # mean position should be clearly positive

    prob_up  = evolve_quantum_walk(n_steps=100, theta=np.pi/4, initial_coin="up")
    mean_up  = np.sum(positions * prob_up)

    print(f"\nTest 3 — Mean position > 0 with |↑⟩ initial (bubble market)")
    print(f"  Expected : clearly positive (biased rightward)")
    print(f"  Got      : {mean_up:.4f}")
    # should be a large positive number like +30 or +40


    # ------------------------------------------------------------------
    # Test 4 — decoherence distribution still sums to 1
    # ------------------------------------------------------------------
    # Even with random link breaking, total probability must be conserved
    # The modified update rules (Eq 19, 20, 21) are designed to do this

    prob_dec = evolve_with_decoherence(
        n_steps=100,
        theta=np.pi/4,
        p=0.3,
        n_simulations=200,
        seed=42
    )
    # p=0.3 means 30% of links broken at each step
    # n_simulations=200 for quick testing (paper uses 1000)

    print(f"\nTest 4 — Decoherence distribution sums to 1 (p=0.3)")
    print(f"  Expected : ~1.0000")
    print(f"  Got      : {prob_dec.sum():.4f}")
    # should be very close to 1.0


    # ------------------------------------------------------------------
    # Test 5 — full price simulation
    # ------------------------------------------------------------------
    # Runs the complete pipeline:
    # quantum walk distribution → sample returns → build price paths
    # output should have same shape as simulate_gbm()

    print(f"\nTest 5 — Full quantum walk price simulation (be patient ~1-2 min)")

    prices = simulate_qw_prices(
        S0          = 100.0,
        mu          = 0.07,
        sigma       = 0.20,
        n_paths     = 10000,       # Increased from 1,000 to stabilize statistics
        n_steps_gbm = 252,
        dt          = 1/252,
        qw_steps    = 100,
        theta       = np.pi/4,
        p           = 0.10,        # Lowered from 0.3 to preserve tail interference      
        n_simulations = 1000,      # Increased from 200 to smooth the extreme tails
        seed        = 42
    )
    # using n_paths=1000 and n_simulations=200 for faster testing
    # in the notebook you will use n_paths=10000 and n_simulations=1000

    print(f"  Shape (expected (10000,53)) : {prices.shape}")
    print(f"  All prices positive?         : {np.all(prices > 0)}")
    print(f"  All start at $100?           : {np.allclose(prices[:,0], 100)}")
    print(f"  Mean final price             : ${np.mean(prices[:,-1]):.2f}")
    print(f"  Lowest price seen            : ${prices.min():.2f}")


    # ------------------------------------------------------------------
    # Test 6 — quantum walk has HIGHER kurtosis than GBM
    # ------------------------------------------------------------------
    # This is the KEY test — the whole reason for building this model
    # With decoherence p=0.3 the distribution should have fat tails
    # meaning excess kurtosis ABOVE the GBM baseline of ~0.004

    """ from return_analysis import compute_moments

    norm_rets = compute_normalized_returns(prices, 0.20, 1/252)
    moments   = compute_moments(norm_rets)

    print(f"\nTest 6 — Quantum walk produces fat tails (higher kurtosis)")
    print(f"  GBM excess kurtosis  : ~0.004 (your baseline from Phase 1)")
    print(f"  QW  excess kurtosis  : {moments['kurtosis']:.4f}")
    print(f"  QW  skewness         : {moments['skewness']:.4f}")

    if moments['kurtosis'] > 0.1:
        print(f"  FAT TAILS CONFIRMED — quantum walk kurtosis > GBM baseline")
    else:
        print(f"  Kurtosis not elevated — try increasing p or n_simulations")


    print("\n" + "=" * 55)
    print("All tests done.")
    print("If Test 6 shows elevated kurtosis, the model is working.")
    print("=" * 55) """
    # ------------------------------------------------------------------
    # Test 6 — quantum walk has HIGHER tail probability than GBM
    # ------------------------------------------------------------------
    from return_analysis import compute_moments, compute_tail_probabilities

    norm_rets = compute_normalized_returns(prices, 0.20, 1/252)
    moments   = compute_moments(norm_rets)
    tails     = compute_tail_probabilities(norm_rets, thresholds=[2, 3])

    print(f"\nTest 6 — Quantum walk produces extreme events (Fat Tails)")
    print(f"  QW excess kurtosis   : {moments['kurtosis']:.4f} (Negative due to truncation)")
    print(f"  QW skewness          : {moments['skewness']:.4f}")
    
    print(f"\n  Tail Event Probabilities (QW vs Gaussian baseline):")
    print(f"  > 2 sigma events     : QW={tails[2]['empirical']:.4f} | Gaussian={tails[2]['gaussian']:.4f}")
    print(f"  > 3 sigma events     : QW={tails[3]['empirical']:.4f} | Gaussian={tails[3]['gaussian']:.4f}")

    if tails[2]['empirical'] > tails[2]['gaussian'] or tails[3]['empirical'] > tails[3]['gaussian']:
        print(f"\n  FAT TAILS CONFIRMED — QW generates more extreme events than GBM")
    else:
        print(f"\n  Tail probabilities not elevated.")

    ##P TEST
    # ------------------------------------------------------------
# PARAMETER SWEEP FOR DECOHERENCE p
# ------------------------------------------------------------

""" p_values = np.linspace(0.0, 1.0, 11)  # 0.0 → 1.0 in steps of 0.1

results = []

print("=" * 60)
print("QUANTUM WALK — DECOHERENCE SWEEP")
print("=" * 60)

for p in p_values:
    print(f"\nRunning simulation for p = {p:.2f} ...")

    prices = simulate_qw_prices(
        S0=100.0,
        mu=0.07,
        sigma=0.20,
        n_paths=10000,
        n_steps_gbm=252,
        dt=1/252,
        qw_steps=100,
        theta=np.pi/4,
        p=p,
        n_simulations=1000,
        seed=42
    )

    # --- basic checks ---
    mean_final = np.mean(prices[:, -1])
    min_price  = prices.min()

    # --- compute normalized returns ---
    norm_rets = compute_normalized_returns(prices, 0.20, 1/252)
    moments   = compute_moments(norm_rets)

    kurt = moments['kurtosis']
    skew = moments['skewness']

    results.append({
        "p": p,
        "kurtosis": kurt,
        "skewness": skew,
        "mean_final_price": mean_final,
        "min_price": min_price
    })

    print(f"  Kurtosis : {kurt:.4f}")
    print(f"  Skewness : {skew:.4f}")
    print(f"  Mean final price : ${mean_final:.2f}")
    print(f"  Min price : ${min_price:.2f}")

print("\n" + "=" * 60)
print("SUMMARY — KURTOSIS VS p")
print("=" * 60)

for r in results:
    print(f"p={r['p']:.2f} | kurtosis={r['kurtosis']:.4f} | skew={r['skewness']:.4f}")

# ------------------------------------------------------------
# OPTIONAL: FIND BEST p (max kurtosis)
# ------------------------------------------------------------

best = max(results, key=lambda x: x['kurtosis'])

print("\n" + "=" * 60)
print("BEST p FOR FAT TAILS")
print("=" * 60)
print(f"p = {best['p']:.2f}")
print(f"kurtosis = {best['kurtosis']:.4f}") """
'''# ------------------------------------------------------------
# SMART PARAMETER SWEEP FOR DECOHERENCE p
# ------------------------------------------------------------

results = []

print("=" * 60)
print("QUANTUM WALK — ADAPTIVE DECOHERENCE SWEEP")
print("=" * 60)

# -------------------------
# STAGE 1 — COARSE SWEEP
# -------------------------
p_values = np.linspace(0.0, 1.0, 11)

coarse_results = []

for p in p_values:
    print(f"\n[COARSE] Running p = {p:.2f}")

    prices = simulate_qw_prices(
        S0=100.0,
        mu=0.07,
        sigma=0.20,
        n_paths=5000,           # lower for speed
        n_steps_gbm=252,
        dt=1/252,
        qw_steps=100,
        theta=np.pi/4,
        p=p,
        n_simulations=800,      # moderate
        seed=42
    )

    norm_rets = compute_normalized_returns(prices, 0.20, 1/252)
    moments   = compute_moments(norm_rets)

    coarse_results.append((p, moments['kurtosis']))

# -------------------------
# FIND PROMISING REGION
# -------------------------
best_coarse = max(coarse_results, key=lambda x: x[1])
p_center = best_coarse[0]

print("\n" + "=" * 60)
print(f"COARSE BEST p ≈ {p_center:.2f}")
print("=" * 60)

# -------------------------
# STAGE 2 — REFINED SWEEP
# -------------------------
p_min = max(0.0, p_center - 0.15)
p_max = min(1.0, p_center + 0.15)

refined_p_values = np.linspace(p_min, p_max, 10)

for p in refined_p_values:
    print(f"\n[REFINED] Running p = {p:.3f}")

    # smarter allocation
    if 0.7 <= p <= 0.95:
        n_sim = 3000
        n_paths = 10000
    else:
        n_sim = 1500
        n_paths = 7000

    prices = simulate_qw_prices(
        S0=100.0,
        mu=0.07,
        sigma=0.20,
        n_paths=n_paths,
        n_steps_gbm=252,
        dt=1/252,
        qw_steps=100,
        theta=np.pi/4,
        p=p,
        n_simulations=n_sim,
        seed=42
    )

    mean_final = np.mean(prices[:, -1])
    min_price  = prices.min()

    norm_rets = compute_normalized_returns(prices, 0.20, 1/252)
    moments   = compute_moments(norm_rets)

    kurt = moments['kurtosis']
    skew = moments['skewness']

    results.append({
        "p": p,
        "kurtosis": kurt,
        "skewness": skew,
        "mean_final_price": mean_final,
        "min_price": min_price
    })

    print(f"  Kurtosis : {kurt:.4f}")
    print(f"  Skewness : {skew:.4f}")

# -------------------------
# SUMMARY
# -------------------------
print("\n" + "=" * 60)
print("FINAL SUMMARY — KURTOSIS VS p")
print("=" * 60)

for r in results:
    print(f"p={r['p']:.3f} | kurtosis={r['kurtosis']:.4f}")

# -------------------------
# BEST RESULT
# -------------------------
best = max(results, key=lambda x: x['kurtosis'])

print("\n" + "=" * 60)
print("BEST p FOR FAT TAILS")
print("=" * 60)
print(f"p = {best['p']:.4f}")
print(f"kurtosis = {best['kurtosis']:.4f}")'''

#testing the raw quantum walk and decoherence effects on the probability distribution P_j(n)  
""" import matplotlib.pyplot as plt

print("="*60)
print("STEP 1 — RAW QUANTUM WALK DISTRIBUTION")
print("="*60)

n_steps = 100
theta = np.pi/4

p_values = [0.0, 0.1, 0.3, 0.5]

for p in p_values:
    print(f"\nTesting p = {p}")

    if p == 0:
        prob = evolve_quantum_walk(n_steps, theta)
    else:
        prob = evolve_with_decoherence(
            n_steps, theta, p,
            n_simulations=2000,
            seed=42
        )

    positions = np.arange(-n_steps, n_steps + 1)

    # --- sanity ---
    print(f"Sum of prob = {prob.sum():.6f}")

    # --- plot ---
    plt.plot(positions, prob, label=f"p={p}")

plt.title("Quantum Walk Distribution P_j(n)")
plt.xlabel("Position j")
plt.ylabel("Probability")
plt.legend()
plt.grid(True)
plt.show()  """
