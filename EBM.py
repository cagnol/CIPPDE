# -*- coding: utf-8 -*-
"""
The backward Euler method for y' = -3y, y(0) = 1, on [0, 10]
CentraleSupelec - Based on the work of John Cagnol and Corentin Jeudy
Revised in 2026 with the help of Claude (Anthropic)

With the time step h, the scheme computes approximations z_n of y(t_n)
at the times t_n = n h, n = 0, 1, ..., N (with N h = T):
    z_0 = y0   and   z_{n+1} = z_n + h f(t_{n+1}, z_{n+1}).
z_{n+1} appears on both sides: at each step, an equation is solved.
The program runs it for h = 1, 0.1 and 0.01, prints the largest error
max_n |z_n - y(t_n)| and plots the solutions and the errors.
"""

import numpy as np               # arrays and maths functions (np.exp...)
import matplotlib.pyplot as plt  # plots
from scipy.optimize import fsolve  # numerical solution of g(X) = 0


# ---- 1. The problem: y' = f(t, y) on [0, T], y(0) = y0 ----------------

T = 10.0     # final time
y0 = 1.0     # initial condition


def f(t, y):
    """Right-hand side of the ODE."""
    return -3 * y


def y_exact(t):
    """Exact solution, used to measure the error of the scheme."""
    return y0 * np.exp(-3 * t)


# ---- 2. The scheme ----------------------------------------------------

def g(X, z_n, t_next, h):
    """z_{n+1} is the root X of g(X) = X - z_n - h f(t_{n+1}, X)."""
    return X - z_n - h * f(t_next, X)


def backward_euler(h):
    """Return the arrays t = [t_0, ..., t_N] and z = [z_0, ..., z_N]."""
    N = round(T / h)             # number of steps
    t = h * np.arange(N + 1)     # np.arange(N + 1) is [0, 1, ..., N]
    z = np.zeros(N + 1)          # N + 1 zeros, replaced below
    z[0] = y0                    # Python numbers the entries from 0
    for n in range(N):           # n takes the values 0, 1, ..., N - 1
        # Solve g(X) = 0, starting the search from X = z_n. args gives
        # the other arguments of g. fsolve returns an array holding one
        # value, hence the [0]. (Here f is linear, so the equation can
        # also be solved by hand: z_{n+1} = z_n / (1 + 3h).)
        z[n + 1] = fsolve(g, z[n], args=(z[n], t[n + 1], h))[0]
    return t, z


# ---- 3. Run the scheme for three time steps and draw the results ------

# One line per run: the step h, then how its curves are drawn (line
# style: "o-" dots joined by a line, "--" dashes, "-." dashes and dots;
# colour; label in the legend, in LaTeX between $ signs).
runs = [(1.0,  "o-", "tab:blue",   "$h = 1$"),
        (0.1,  "--", "tab:orange", "$h = 10^{-1}$"),
        (0.01, "-.", "tab:purple", "$h = 10^{-2}$")]

plt.rcParams.update({"font.size": 9, "legend.fontsize": 8})  # text sizes
# one figure, two panels side by side: solutions (left), errors (right)
fig, (ax_sol, ax_err) = plt.subplots(1, 2, figsize=(4.7, 2.1))

for h, style, color, label in runs:    # the loop takes the runs in turn
    t, z = backward_euler(h)
    error = np.abs(z - y_exact(t))      # the array of the |z_n - y(t_n)|
    # print h and the largest error, as in "max|...| = 2.002e-01"
    print(f"h = {h:<5g} max|z_n - y(t_n)| = {error.max():.3e}")

    left = t <= 2                       # True where t_n <= 2, else False
    ax_sol.plot(t[left], z[left], style, color=color, ms=3, label=label)
    # error[0] = 0 cannot be drawn on a log scale: start from n = 1
    ax_err.semilogy(t[1:], error[1:], style, color=color, ms=3)


# ---- 4. Finish and save the figure ------------------------------------

s = np.linspace(0, 2, 201)              # 201 points of [0, 2]
ax_sol.plot(s, y_exact(s), "k", lw=0.8, label="$y(t) = e^{-3t}$")
ax_sol.set(xlabel="$t$", ylabel="$z_n$")
ax_err.set(xlabel="$t$", ylabel="$|z_n - y(t_n)|$")
fig.tight_layout()                      # space the panels evenly
fig.legend(loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 0.97))  # one legend, above the panels
# a transparent background lets the picture blend into the page
fig.savefig("EBM.png", dpi=300, bbox_inches="tight", transparent=True)
plt.show()                              # open a window with the figure
