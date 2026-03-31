# =====================================================================
# LAYER 5 - visualization.py
# =====================================================================
# This file turns numbers into pictures.
# Layers 1-4 generated and analyzed prices.
# Layer 5 draws charts so you can SEE what those numbers mean.
#
# Think of it like this:
#   Layer 4 = a doctor reading your blood test numbers
#   Layer 5 = the doctor drawing charts on the wall so YOU understand
#
# Every function in this file:
#   - takes data as input
#   - draws one specific plot
#   - saves it as a PNG file in your outputs/ folder
#   - shows it on your screen
# =====================================================================


# ---------------------------------------------------------------------
# IMPORTS — tools we need from other libraries
# ---------------------------------------------------------------------

import numpy as np
# numpy handles all the number crunching
# we use it to sort arrays, compute means, create ranges etc.

from pathlib import Path

import matplotlib.pyplot as plt
# matplotlib is the entire plotting library
# plt is the shorthand name we give it
# every drawing command starts with plt. or ax.
# think of plt as your paintbrush and canvas combined

from scipy.stats import norm
# norm gives us access to the Gaussian (normal) distribution
# we use it for two things:
#   norm.pdf(x)  = height of the bell curve at position x
#   norm.ppf(p)  = what x value cuts off the bottom p% of the Gaussian
#   norm.cdf(x)  = what fraction of the Gaussian is below x

from gbm_simulator import (
    simulate_gbm,
    compute_log_returns,
    compute_normalized_returns
)
# borrow these three functions from Layer 3
# simulate_gbm          = generates price paths
# compute_log_returns   = turns prices into log returns
# compute_normalized_returns = divides returns by sigma*sqrt(dt) so std=1

from return_analysis import (
    compute_variance_over_time,
    compute_tail_probabilities
)
# borrow these two functions from Layer 4
# compute_variance_over_time  = variance of log prices at each time step
# compute_tail_probabilities  = how often extreme events occur vs Gaussian


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _output_file(filename):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR / filename


# =====================================================================
# PLOT 1 — PRICE PATH FAN CHART
# =====================================================================
# This is the classic "stock simulation" chart you see in finance textbooks
# It shows many possible futures spreading out like a fan
# The further into the future you look, the wider the fan gets
# =====================================================================

def plot_price_paths(prices, time_grid, n_display=100,
                     title="GBM Simulated Price Paths"):

    # prices    = the full (n_paths, n_steps+1) price array from Layer 3
    # time_grid = the [0, dt, 2dt, ..., T] time array from Layer 2
    # n_display = how many paths to actually draw on screen
    #             you have 10,000 paths but drawing all of them
    #             would make the plot completely black and unreadable
    #             100 paths is enough to show the spread visually
    # title     = text that appears at the top of the chart


    # ------------------------------------------------------------------
    # STEP 1: create a blank canvas to draw on
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(12, 6))
    # plt.subplots() creates two objects:
    #   fig = the entire figure including borders and padding
    #         think of this as the picture frame
    #   ax  = the actual drawing area inside the frame
    #         think of this as the white canvas inside the frame
    # figsize=(12, 6) sets the canvas size in inches
    #   12 inches wide, 6 inches tall
    #   this ratio (2:1) looks clean for time series plots


    # ------------------------------------------------------------------
    # STEP 2: draw each individual price path as a thin blue line
    # ------------------------------------------------------------------

    for i in range(n_display):
        # loop n_display times (default 100)
        # each iteration i is a different path number (0, 1, 2, ... 99)

        ax.plot(
            time_grid,      # x axis = time in years [0, 0.004, 0.008, ... 1.0]
            prices[i, :],   # y axis = prices for path i across all time steps
                            # prices[i, :] means: row i, all columns
                            # this is one complete price journey from day 0 to day 252

            alpha=0.3,      # transparency: 0=invisible, 1=solid
                            # 0.3 means 70% transparent
                            # WHY: when 100 lines overlap, areas where
                            # many paths cluster appear darker automatically
                            # it is like a heat map built from overlapping lines
                            # areas with many paths = dark blue
                            # areas with few paths  = light blue

            linewidth=0.8,  # very thin lines
                            # thin lines overlap without creating a solid blob
                            # 0.8 is slightly thinner than the default (1.5)

            color="steelblue"
                            # a calm, professional-looking blue
                            # all 100 paths get the same colour
                            # the transparency handles the visual density
        )


    # ------------------------------------------------------------------
    # STEP 3: draw the mean path as one thick red line on top
    # ------------------------------------------------------------------

    ax.plot(
        time_grid,

        np.mean(prices[:n_display, :], axis=0),
        # np.mean(..., axis=0) computes the average DOWN each column
        # prices[:n_display, :] means: first n_display rows, all columns
        # so at each time step t, we average the price across all 100 paths
        # the result is one array of length (n_steps+1,)
        # this represents the "average journey" of all 100 paths
        # it grows smoothly upward following exp(mu * t)

        color="darkred",    # dark red stands out clearly against the blue paths
        linewidth=2.0,      # twice as thick as the individual paths
                            # this ensures the mean path is always visible
        label="Mean path"   # this text appears in the legend box
                            # it identifies what the red line represents
    )


    # ------------------------------------------------------------------
    # STEP 4: add labels, title, legend and grid
    # ------------------------------------------------------------------

    ax.set_xlabel("Time (years)", fontsize=12)
    # writes "Time (years)" below the x axis
    # fontsize=12 makes it readable without being too large

    ax.set_ylabel("Stock Price ($)", fontsize=12)
    # writes "Stock Price ($)" to the left of the y axis
    # the $ symbol reminds the reader these are dollar values

    ax.set_title(title, fontsize=14)
    # writes the title at the top of the chart
    # fontsize=14 is slightly larger than the axis labels
    # so it stands out as the headline

    ax.legend(fontsize=11)
    # draws the legend box
    # the legend shows a small red line next to the text "Mean path"
    # this is created automatically from the label= argument above

    ax.grid(True, alpha=0.3)
    # adds faint grid lines behind the data
    # True means show the grid
    # alpha=0.3 makes grid lines very light so they do not compete
    # with the actual data lines


    # ------------------------------------------------------------------
    # STEP 5: save and display the plot
    # ------------------------------------------------------------------

    plt.tight_layout()
    # automatically adjusts all the spacing inside the figure
    # prevents axis labels from being cut off at the edges
    # always call this before saving

    plt.savefig(_output_file("price_paths.png"), dpi=150, bbox_inches="tight")
    # saves the plot as a PNG image file
    # "../outputs/price_paths.png" means:
    #   ..         = go up one folder (from src/ to quantum_gbm_project/)
    #   /outputs/  = then go into the outputs folder
    #   price_paths.png = save as this filename
    # dpi=150 = dots per inch, controls image sharpness
    #           150 is crisp for screens, not too large a file
    # bbox_inches="tight" = crop extra white space around the edges

    plt.show()
    # displays the plot in a popup window on your screen
    # the script pauses here until you close the window

    print("Plot saved: outputs/price_paths.png")
    # confirms the file was saved so you know where to find it


# =====================================================================
# PLOT 2 — RETURN HISTOGRAM WITH GAUSSIAN OVERLAY
# =====================================================================
# This is the most important plot in the entire project
# It directly answers the question: are returns Gaussian or not?
#
# You draw a bar chart (histogram) of your actual returns
# Then you draw the theoretical Gaussian bell curve on top
# If the bars match the curve closely = Gaussian
# If the bars are taller in the middle and wider at the edges = fat tails
#
# For GBM: bars will match the curve almost perfectly
# For Quantum Walk: bars will stick out beyond the curve at the edges
# =====================================================================

def plot_return_histogram(normalized_returns, title="Return Distribution",
                          label="GBM", color="steelblue"):

    # normalized_returns = returns divided by sigma*sqrt(dt)
    #                      so mean=0 and std=1
    #                      this lets you compare to N(0,1) directly
    # title              = text at top of chart
    # label              = identifies the model (used in filename and legend)
    # color              = bar colour (blue for GBM, green for quantum walk)


    # ------------------------------------------------------------------
    # STEP 1: flatten the return array and create canvas
    # ------------------------------------------------------------------

    r = normalized_returns.flatten()
    # your returns array has shape (n_paths, n_steps) = (10000, 252)
    # that is 2,520,000 individual return values
    # .flatten() collapses the entire 2D grid into one long 1D list
    # you do this because you want statistics across ALL returns
    # not separated by path or time step
    # think of it as: tip a box of chocolates onto a table
    # instead of rows, you now have one long line

    fig, ax = plt.subplots(figsize=(10, 6))
    # same canvas creation as before
    # 10 inches wide, 6 inches tall
    # slightly narrower than the price path chart because
    # a histogram does not need as much horizontal space


    # ------------------------------------------------------------------
    # STEP 2: draw the histogram bars
    # ------------------------------------------------------------------

    ax.hist(
        r,              # the data: your 2.52 million return values

        bins=100,       # divide the x axis range into 100 equal buckets
                        # for each bucket, count how many returns fall in it
                        # draw a bar whose height = that count
                        # MORE bins = more detail but noisier bars
                        # FEWER bins = smoother but less detail
                        # 100 is a good balance for 2.5 million data points
                        #
                        # ANALOGY: imagine sorting 2.5 million grains of sand
                        # by colour into 100 colour buckets
                        # the bar chart shows how many grains are in each bucket

        density=True,   # CRITICAL setting
                        # instead of showing raw counts on the y axis
                        # it normalises so the TOTAL AREA of all bars = 1
                        # this turns the histogram into a probability density
                        # WHY: you need this to compare with the Gaussian curve
                        # the Gaussian curve also has area = 1
                        # without density=True the scales would be completely different
                        #
                        # THE MATH: each bar height = count / (n * bin_width)
                        # this ensures: sum(height * bin_width) = 1

        alpha=0.6,      # 40% transparent
                        # you draw the Gaussian curve ON TOP of the bars
                        # making bars slightly transparent means you can see
                        # both the bars AND the curve where they overlap

        color=color,    # bar fill colour (steelblue for GBM)

        label=label,    # appears in legend (e.g. "GBM")

        edgecolor="none"
                        # no black outline around each bar
                        # with 100 bars the outlines would create visual clutter
                        # removing them gives a cleaner smoother look
    )


    # ------------------------------------------------------------------
    # STEP 3: draw the theoretical Gaussian bell curve on top
    # ------------------------------------------------------------------

    x = np.linspace(r.min(), r.max(), 300)
    # creates 300 evenly spaced x values from the minimum return to maximum
    # these are the x coordinates where we will evaluate the Gaussian
    # WHY 300: you want the curve to look smooth
    # connecting 300 points looks like a smooth continuous curve
    # connecting only 10 points would look like a jagged zigzag
    # r.min() and r.max() ensure the curve covers exactly the same
    # range as your data

    gauss = norm.pdf(x, 0, 1)
    # for each x value, compute the height of the standard Gaussian
    # norm.pdf(x, mean, std) = probability density function
    # mean=0, std=1 because your returns are normalized
    #
    # THE FORMULA:
    # pdf(x) = (1 / sqrt(2*pi)) * exp(-x^2 / 2)
    #
    # at x=0:   pdf = 0.3989  (the peak of the bell)
    # at x=1:   pdf = 0.2420
    # at x=2:   pdf = 0.0540
    # at x=3:   pdf = 0.0044  (almost flat out here)
    #
    # this gives you 300 height values for the smooth red curve

    ax.plot(
        x,              # x coordinates (300 evenly spaced points)
        gauss,          # y coordinates (Gaussian heights at each x)
        color="darkred",
        linewidth=2.0,  # thick enough to see clearly above the bars
        label="Gaussian N(0,1)"
                        # appears in legend so reader knows what red means
    )


    # ------------------------------------------------------------------
    # STEP 4: labels, legend, grid, save
    # ------------------------------------------------------------------

    ax.set_xlabel("Normalized Return (σ units)", fontsize=12)
    # x axis label explains the units
    # "σ units" means returns are measured in standard deviations
    # x=2 means "this return is 2 standard deviations above average"

    ax.set_ylabel("Probability Density", fontsize=12)
    # y axis label
    # "Probability Density" not "Probability" because density=True
    # the actual probability of a range is the AREA not the height

    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        _output_file(f"return_histogram_{label}.png"),
        # f-string: the {label} gets replaced with the actual label value
        # if label="GBM"        → saves as return_histogram_GBM.png
        # if label="QuantumWalk" → saves as return_histogram_QuantumWalk.png
        # this automatic naming means both models get separate files
        dpi=150,
        bbox_inches="tight"
    )
    plt.show()
    print(f"Plot saved: outputs/return_histogram_{label}.png")


# =====================================================================
# PLOT 3 — LOG SCALE TAIL DISTRIBUTION
# =====================================================================
# This is the same histogram as Plot 2 but with the y axis on LOG scale
#
# WHY LOG SCALE:
# On a normal y axis the tails are tiny numbers (like 0.0001)
# They look completely flat and you cannot see any differences
# On a log scale, small numbers get stretched upward dramatically
# Fat tails become VISUALLY obvious instead of hiding in the noise
#
# HOW TO READ THIS PLOT:
# A perfect Gaussian looks like an inverted parabola (U shape flipped)
# A fat tailed distribution has tails that decay MORE SLOWLY
# They sit ABOVE the Gaussian curve in the tail regions
# =====================================================================

def plot_log_scale_tails(normalized_returns,
                         title="Return Distribution — Log Scale",
                         label="GBM",
                         color="steelblue"):

    r = normalized_returns.flatten()
    # same flattening as Plot 2 — collapse 2D array to 1D list

    fig, ax = plt.subplots(figsize=(10, 6))


    # ------------------------------------------------------------------
    # STEP 1: draw the histogram (identical to Plot 2)
    # ------------------------------------------------------------------

    ax.hist(
        r,
        bins=100,
        density=True,
        alpha=0.6,
        color=color,
        label=label,
        edgecolor="none"
    )
    # exactly the same histogram as Plot 2
    # the only thing that changes is the y axis scale below


    # ------------------------------------------------------------------
    # STEP 2: draw the Gaussian reference curve
    # ------------------------------------------------------------------

    x = np.linspace(-6, 6, 300)
    # fixed range -6 to +6 standard deviations
    # WHY fixed instead of r.min() to r.max():
    # you want both plots (GBM and Quantum Walk) to have the same x range
    # so they are directly comparable when placed side by side
    # -6 to +6 covers all meaningful return values

    gauss = norm.pdf(x, 0, 1)
    # same Gaussian formula as Plot 2
    # pdf(x) = (1/sqrt(2*pi)) * exp(-x^2/2)

    ax.plot(x, gauss,
            color="darkred",
            linewidth=2.0,
            label="Gaussian N(0,1)")


    # ------------------------------------------------------------------
    # STEP 3: switch y axis to LOG scale — this is the key line
    # ------------------------------------------------------------------

    ax.set_yscale("log")
    # THIS ONE LINE is the entire difference from Plot 2
    # it switches the y axis from:
    #   linear:  0, 0.1, 0.2, 0.3, 0.4  (equal spacing)
    # to:
    #   log:     0.0001, 0.001, 0.01, 0.1, 1  (each step is 10x larger)
    #
    # WHAT THIS DOES TO THE GAUSSIAN:
    # On log scale, Gaussian pdf(x) = exp(-x^2/2) / sqrt(2*pi)
    # taking log: log(pdf) = -x^2/2 - constant
    # this is a PARABOLA (quadratic in x)
    # so on a log scale the Gaussian looks like a downward parabola
    #
    # WHAT FAT TAILS LOOK LIKE:
    # A power law tail decays as x^(-alpha)
    # taking log: log(pdf) = -alpha * log(x)
    # this is a STRAIGHT LINE on a log-log plot
    # so fat tails appear as nearly straight lines instead of a curving parabola
    # they sit ABOVE the parabola in the tail regions
    #
    # ANALOGY: imagine two mountains
    # Mountain A (Gaussian) has steep cliffs that fall away fast
    # Mountain B (fat tails) has gentle slopes that extend far
    # on a normal scale both look similar near the peak
    # on log scale you can clearly see mountain B's slopes extending further


    # ------------------------------------------------------------------
    # STEP 4: set axis limits for consistent comparison
    # ------------------------------------------------------------------

    ax.set_xlim(-6, 6)
    # fix x axis to always show -6 to +6 standard deviations
    # this ensures GBM and Quantum Walk plots have identical x ranges
    # making side-by-side comparison fair and accurate

    ax.set_ylim(1e-6, 1)
    # fix y axis from 0.000001 to 1
    # 1e-6 means 10^(-6) = 0.000001
    # on log scale this shows 6 orders of magnitude of probability
    # WHY: events at 5+ standard deviations have probability around 0.000001
    # setting the floor at 1e-6 lets you see those extreme tail events
    # without this the plot would cut off the tails early


    # ------------------------------------------------------------------
    # STEP 5: labels, grid, save
    # ------------------------------------------------------------------

    ax.set_xlabel("Normalized Return (σ units)", fontsize=12)
    ax.set_ylabel("Probability Density (log scale)", fontsize=12)
    # the "(log scale)" reminder is important
    # readers unfamiliar with log plots could misinterpret the y axis

    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)

    ax.grid(True, alpha=0.3, which="both")
    # which="both" is specific to log scale plots
    # on a log scale there are:
    #   MAJOR gridlines at: 0.0001, 0.001, 0.01, 0.1, 1
    #   MINOR gridlines at: 0.0002, 0.0003, ... between each major
    # which="both" shows both major and minor gridlines
    # this helps readers read off specific probability values

    plt.tight_layout()
    plt.savefig(
        _output_file(f"log_tails_{label}.png"),
        dpi=150,
        bbox_inches="tight"
    )
    plt.show()
    print(f"Plot saved: outputs/log_tails_{label}.png")


# =====================================================================
# PLOT 4 — VARIANCE SCALING OVER TIME
# =====================================================================
# This plot answers: how does uncertainty grow over time?
#
# GBM theory predicts:  Var[log S(t)] = sigma^2 * t
# This means: double the time = double the variance (LINEAR growth)
# On a log-log plot: slope = 1
#
# Quantum walk predicts: variance grows as t^2 (QUADRATIC growth)
# On a log-log plot: slope = 2
#
# This slope difference (1 vs 2) is one of the key findings
# from the paper you are reproducing
#
# This function draws TWO side-by-side plots:
#   LEFT:  linear scale (easy to understand)
#   RIGHT: log-log scale (precise slope measurement)
# =====================================================================

def plot_variance_scaling(prices, time_grid, sigma,
                          title="Variance Scaling Over Time"):

    # prices    = (n_paths, n_steps+1) price array
    # time_grid = [0, dt, 2dt, ..., T] time array
    # sigma     = annualized volatility (needed for theoretical line)
    # title     = text shown above both plots


    # ------------------------------------------------------------------
    # STEP 1: compute empirical and theoretical variance arrays
    # ------------------------------------------------------------------

    variances = compute_variance_over_time(prices)
    # calls your Layer 4 function
    # returns array of shape (n_steps+1,)
    # each value is Var[log S(t)] measured across all 10,000 paths
    # at time t=0 this is 0 (all paths start at same price)
    # it grows as t increases

    T = time_grid[-1]
    # time_grid[-1] means the LAST element of the time grid
    # in Python, [-1] always means the last element
    # for N_STEPS=252 and DT=1/252, this is 1.0 (one full year)

    theoretical = sigma**2 * time_grid
    # creates the theoretical prediction line
    # THE FORMULA: Var[log S(t)] = sigma^2 * t
    # for sigma=0.20 and t ranging from 0 to 1:
    #   at t=0:    theoretical = 0.04 * 0 = 0.000
    #   at t=0.25: theoretical = 0.04 * 0.25 = 0.010
    #   at t=0.50: theoretical = 0.04 * 0.50 = 0.020
    #   at t=1.00: theoretical = 0.04 * 1.00 = 0.040
    # this is a straight line through the origin with slope sigma^2


    # ------------------------------------------------------------------
    # STEP 2: create TWO side-by-side plot areas
    # ------------------------------------------------------------------

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # plt.subplots(1, 2) creates 1 ROW of 2 COLUMNS of plots
    # axes is now an array of 2 drawing areas:
    #   axes[0] = left plot  (linear scale)
    #   axes[1] = right plot (log-log scale)
    # figsize=(14, 5) = 14 inches wide, 5 inches tall
    # wide because you have two plots side by side


    # ------------------------------------------------------------------
    # STEP 3: draw the LEFT plot (linear scale)
    # ------------------------------------------------------------------

    axes[0].plot(
        time_grid,      # x axis: time from 0 to 1 year
        variances,      # y axis: measured variance at each time point
        color="steelblue",
        linewidth=2.0,
        label="Empirical variance"
                        # "empirical" means measured from simulation
                        # as opposed to "theoretical" which is the formula
    )

    axes[0].plot(
        time_grid,
        theoretical,    # y axis: formula prediction sigma^2 * t
        color="darkred",
        linewidth=1.5,
        linestyle="--", # dashed line
                        # standard convention: solid=empirical, dashed=theoretical
                        # this helps readers instantly distinguish
                        # "what we measured" from "what theory predicts"
        label=f"Theory: σ²t = {sigma}²t"
                        # f-string inserts the actual sigma value
                        # if sigma=0.20 this shows: "Theory: σ²t = 0.2²t"
    )

    axes[0].set_xlabel("Time (years)", fontsize=11)
    axes[0].set_ylabel("Variance of log prices", fontsize=11)
    axes[0].set_title("Linear Scale", fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)


    # ------------------------------------------------------------------
    # STEP 4: prepare data for the RIGHT plot (log-log scale)
    # ------------------------------------------------------------------

    t_nonzero   = time_grid[1:]
    # time_grid[1:] means: start from index 1, take everything after
    # this SKIPS the first element which is t=0
    # WHY: at t=0, variance=0, and log(0)=-infinity
    # that would cause an error or make the plot look broken
    # by skipping t=0 you avoid this mathematical problem

    var_nonzero = variances[1:]
    # same idea: skip the first variance value (which is 0)
    # now both arrays start from t=dt (the first real time step)


    # ------------------------------------------------------------------
    # STEP 5: draw the RIGHT plot (log-log scale)
    # ------------------------------------------------------------------

    axes[1].loglog(
        t_nonzero,      # x axis: time (log scale applied automatically)
        var_nonzero,    # y axis: variance (log scale applied automatically)
        color="steelblue",
        linewidth=2.0,
        label="Empirical variance"
    )
    # axes[1].loglog() is a special command
    # it is equivalent to:
    #   axes[1].plot(t, var)
    #   axes[1].set_xscale("log")
    #   axes[1].set_yscale("log")
    # but in one line
    #
    # WHY LOG-LOG:
    # on a log-log plot, a power law y = C * x^n becomes a straight line
    # THE MATH:
    #   if variance = sigma^2 * t^1
    #   take log of both sides:
    #   log(variance) = log(sigma^2) + 1 * log(t)
    #   this is the equation of a straight line: y = c + 1*x
    #   where y=log(variance), x=log(t), slope=1
    #
    # for GBM: slope = 1 (linear diffusion)
    # for quantum walk: slope = 2 (ballistic diffusion)
    # you can MEASURE the slope visually from this plot

    axes[1].loglog(
        t_nonzero,
        sigma**2 * t_nonzero,
        # theoretical line: sigma^2 * t
        # on log-log scale this appears as a straight line with slope=1
        color="darkred",
        linewidth=1.5,
        linestyle="--",
        label="Slope = 1 (GBM theory)"
    )

    axes[1].set_xlabel("Time (years) — log scale", fontsize=11)
    axes[1].set_ylabel("Variance — log scale", fontsize=11)
    axes[1].set_title("Log-Log Scale (slope = diffusion exponent)", fontsize=12)
    # the subtitle explains what to look for
    # "diffusion exponent" is the slope
    # GBM slope = 1, quantum walk slope = 2

    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3, which="both")
    # which="both" shows major AND minor gridlines
    # important on log-log plots to help read off slope values


    # ------------------------------------------------------------------
    # STEP 6: add overall title and save
    # ------------------------------------------------------------------

    plt.suptitle(title, fontsize=14)
    # suptitle = "super title"
    # it sits ABOVE both subplots as one shared title
    # whereas each subplot has its own smaller title
    # ("Linear Scale" and "Log-Log Scale")

    plt.tight_layout()
    plt.savefig(_output_file("variance_scaling.png"), dpi=150, bbox_inches="tight")
    plt.show()
    print("Plot saved: outputs/variance_scaling.png")


# =====================================================================
# PLOT 5 — QQ PLOT (QUANTILE-QUANTILE)
# =====================================================================
# This is the most precise way to check if data is Gaussian
#
# HOW IT WORKS:
# 1. Sort your returns from smallest to largest
# 2. Assign each return a rank (1st smallest, 2nd smallest, etc.)
# 3. For each rank, ask: what value would a perfect Gaussian have here?
# 4. Plot: (Gaussian prediction) on x axis vs (your actual value) on y axis
#
# IF YOUR DATA IS GAUSSIAN:
#   Every dot falls on the diagonal line y=x
#
# IF YOUR DATA HAS FAT TAILS:
#   The extreme dots (top right and bottom left) curve AWAY from the line
#   They sit above the line at the right end (returns are more extreme
#   than Gaussian predicts)
#   They sit below the line at the left end (same idea on the negative side)
#   This creates an S-shaped curve
#
# GBM: dots hug the line closely
# Quantum Walk: S-shaped curve, especially at the extremes
# =====================================================================

def plot_qq(normalized_returns,
            title="QQ Plot — Normalized Returns",
            label="GBM"):

    # ------------------------------------------------------------------
    # STEP 1: sort the empirical returns
    # ------------------------------------------------------------------

    r = normalized_returns.flatten()
    # collapse 2D return array into one long 1D list
    # same as every other function

    r_sorted = np.sort(r)
    # sort ALL returns from smallest (most negative) to largest (most positive)
    # np.sort returns a new sorted array without modifying the original
    # WHY SORT: you need them in order to match with theoretical quantiles
    # the 1st sorted value is your empirical 1st percentile
    # the last sorted value is your empirical 99.9999th percentile

    n = len(r_sorted)
    # total number of return values
    # for 10,000 paths × 252 steps = 2,520,000


    # ------------------------------------------------------------------
    # STEP 2: compute the theoretical Gaussian quantiles
    # ------------------------------------------------------------------

    theoretical_quantiles = norm.ppf(np.linspace(0.001, 0.999, n))
    # this is the core of the QQ plot construction
    # let us break it down:
    #
    # np.linspace(0.001, 0.999, n):
    #   creates n evenly spaced probability values from 0.001 to 0.999
    #   for n=2,520,000 this gives: [0.001, 0.001001, 0.001002, ..., 0.999]
    #   each value is a probability/percentile
    #   WHY 0.001 to 0.999 and not 0 to 1:
    #     norm.ppf(0) = -infinity and norm.ppf(1) = +infinity
    #     these would crash the plot or create absurd axis scales
    #     staying just inside avoids this
    #
    # norm.ppf(p):
    #   ppf = percent point function (inverse of cdf)
    #   given a probability p, returns the x value where
    #   exactly p fraction of the Gaussian falls BELOW x
    #   THE MATH:
    #     norm.ppf(0.01) = -2.326  (1% of Gaussian is below -2.326)
    #     norm.ppf(0.50) =  0.000  (50% of Gaussian is below 0 = the median)
    #     norm.ppf(0.99) = +2.326  (99% of Gaussian is below +2.326)
    #
    # RESULT: theoretical_quantiles is an array of n values
    # showing where a perfect Gaussian would be at each percentile rank
    # this is what you compare your actual sorted returns against


    # ------------------------------------------------------------------
    # STEP 3: create canvas and draw the scatter plot
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 8))
    # square canvas (8×8) because QQ plots should always be square
    # WHY SQUARE: the diagonal reference line should look like a 45-degree line
    # on a non-square canvas it would look wrong and confuse readers

    ax.scatter(
        theoretical_quantiles,  # x axis: what Gaussian PREDICTS at each rank
        r_sorted,               # y axis: what your data ACTUALLY shows at each rank

        alpha=0.1,
        # very transparent because you have 2.5 million points
        # without transparency they would form a completely solid black blob
        # with alpha=0.1: areas where many points overlap appear dark
        # areas with few points appear light
        # this creates a natural density visualization

        s=1,
        # dot size of 1 pixel
        # tiny dots because you have millions of them
        # large dots would completely obscure each other

        color="steelblue",
        label=label
    )


    # ------------------------------------------------------------------
    # STEP 4: draw the diagonal reference line
    # ------------------------------------------------------------------

    lim = max(
        abs(theoretical_quantiles.min()),
        abs(r_sorted.max())
    ) * 1.1
    # find the largest absolute value across both axes
    # this determines how long the diagonal line needs to be
    # multiply by 1.1 to add 10% padding so the line extends
    # slightly beyond all the data points
    #
    # EXAMPLE:
    # if your most extreme return is 5.2 standard deviations
    # and the theoretical quantile there is 4.8
    # then lim = max(4.8, 5.2) * 1.1 = 5.72
    # the diagonal line will go from (-5.72, -5.72) to (+5.72, +5.72)

    ax.plot(
        [-lim, lim],    # x coordinates: from -lim to +lim
        [-lim, lim],    # y coordinates: from -lim to +lim (same values!)
                        # plotting (x, x) gives the diagonal line y=x
                        # this is the line where empirical = theoretical
                        # meaning perfect Gaussian match

        color="darkred",
        linewidth=1.5,
        linestyle="--",
        label="Perfect Gaussian line"
    )


    # ------------------------------------------------------------------
    # STEP 5: labels, equal aspect ratio, save
    # ------------------------------------------------------------------

    ax.set_xlabel("Theoretical Gaussian Quantiles", fontsize=12)
    # x axis: what the Gaussian predicts
    # values here are in standard deviations

    ax.set_ylabel("Empirical Quantiles", fontsize=12)
    # y axis: what your actual data shows
    # values here are also in standard deviations (normalized returns)

    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    ax.set_aspect("equal")
    # CRITICAL for QQ plots
    # forces both x and y axes to have the SAME scale per unit
    # without this the diagonal reference line would not look like 45 degrees
    # it might look like 30 degrees or 60 degrees depending on data range
    # which would make the plot misleading
    # with equal aspect ratio:
    #   if x goes from -5 to +5 covering 10 units
    #   then y also covers 10 units in the same physical space
    #   the diagonal y=x genuinely looks diagonal

    plt.tight_layout()
    plt.savefig(
        _output_file(f"qq_plot_{label}.png"),
        dpi=150,
        bbox_inches="tight"
    )
    plt.show()
    print(f"Plot saved: outputs/qq_plot_{label}.png")


# =====================================================================
# VERIFICATION BLOCK — runs when you execute python visualization.py
# =====================================================================

if __name__ == "__main__":
    # everything indented under this line ONLY runs when you directly
    # execute: python visualization.py
    # it does NOT run when another file imports from this file
    # this lets the file work both as a standalone script AND as a module

    print("=" * 55)
    print("LAYER 5 — GENERATING ALL PLOTS")
    print("=" * 55)

    # ------------------------------------------------------------------
    # SHARED SETTINGS — used by all 5 plots
    # ------------------------------------------------------------------

    S0      = 100.0     # starting stock price: $100
    MU      = 0.07      # annual drift: 7% per year
    SIGMA   = 0.20      # annual volatility: 20% per year
    N_PATHS = 10000     # number of simulated paths
    N_STEPS = 252       # one trading year of daily steps
    DT      = 1 / 252   # daily time step (1 day as fraction of year)
    SEED    = 42        # fixed seed for reproducibility


    # ------------------------------------------------------------------
    # GENERATE THE DATA — used by all 5 plots
    # ------------------------------------------------------------------

    prices = simulate_gbm(S0, MU, SIGMA, N_PATHS, N_STEPS, DT, SEED)
    # generates (10000, 253) array of simulated GBM prices
    # this is the data all 5 plots will visualize

    time_grid = np.linspace(0, N_STEPS * DT, N_STEPS + 1)
    # creates [0, 1/252, 2/252, ..., 1.0]
    # 253 evenly spaced time points matching the price array columns

    norm_rets = compute_normalized_returns(prices, SIGMA, DT)
    # computes normalized log returns
    # shape (10000, 252), mean~0, std~1
    # used by histogram, log tail, and QQ plots


    # ------------------------------------------------------------------
    # GENERATE ALL 5 PLOTS
    # ------------------------------------------------------------------

    print("\nGenerating Plot 1 — Price Paths...")
    plot_price_paths(
        prices,
        time_grid,
        n_display=100,
        title="GBM Simulated Price Paths (100 of 10,000)"
    )
    # draws the fan chart showing 100 blue paths spreading over time

    print("Generating Plot 2 — Return Histogram...")
    plot_return_histogram(
        norm_rets,
        title="GBM Return Distribution vs Gaussian",
        label="GBM",
        color="steelblue"
    )
    # draws bars of actual return distribution vs red Gaussian curve

    print("Generating Plot 3 — Log Scale Tails...")
    plot_log_scale_tails(
        norm_rets,
        title="GBM Return Distribution — Log Scale",
        label="GBM",
        color="steelblue"
    )
    # same as Plot 2 but y axis on log scale to reveal tail behaviour

    print("Generating Plot 4 — Variance Scaling...")
    plot_variance_scaling(
        prices,
        time_grid,
        SIGMA,
        title="Variance Scaling — GBM vs Theory"
    )
    # draws linear and log-log plots of variance over time
    # confirms slope=1 for GBM (linear diffusion)

    print("Generating Plot 5 — QQ Plot...")
    plot_qq(
        norm_rets,
        title="QQ Plot — GBM Returns vs Gaussian",
        label="GBM"
    )
    # draws empirical quantiles vs theoretical Gaussian quantiles
    # confirms dots hug the diagonal for GBM

    print("\n" + "=" * 55)
    print("All 5 plots generated and saved to outputs/")
    print("Check your outputs/ folder for the PNG files")
    print("=" * 55)
