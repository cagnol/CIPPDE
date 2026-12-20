# -*- coding: utf-8 -*-
"""
The Lorenz system, approximated with the forward Euler method
CentraleSupelec - Based on the work of John Cagnol and Corentin Jeudy
Revised in 2026 with the help of Claude (Anthropic)

    x' = sigma (y - x),   y' = x (rho - z) - y,   z' = x y - beta z,
where x is the convection rate, y the horizontal temperature variation
and z the vertical temperature variation. With the time step dt, the
forward Euler scheme gives x_{n+1} = x_n + dt sigma (y_n - x_n), and
likewise for y and z.
"""

import numpy as np               # arrays
import matplotlib.pyplot as plt  # plots

sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0   # Lorenz's parameters
T = 50.0                                   # final time
dt = 0.01                                  # time step
N = round(T / dt)                          # number of steps
print(f"T = {T}, dt = {dt}, N = {N}")

# x_n, y_n and z_n, for n = 0, 1, ..., N, are stored in three arrays
x = np.zeros(N + 1)
y = np.zeros(N + 1)
z = np.zeros(N + 1)
x[0], y[0], z[0] = 1.0, 1.0, 1.0           # initial conditions

for n in range(N):                         # n = 0, 1, ..., N - 1
    # the three right-hand sides use only the values at time t_n
    x[n + 1] = x[n] + dt * sigma * (y[n] - x[n])
    y[n + 1] = y[n] + dt * (x[n] * (rho - z[n]) - y[n])
    z[n + 1] = z[n] + dt * (x[n] * y[n] - beta * z[n])

plt.rcParams.update({"font.size": 9})      # text size
fig = plt.figure(figsize=(5.6, 4.6))
ax = fig.add_subplot(projection="3d")      # axes in three dimensions
ax.plot(x, y, z, lw=0.6)                   # the curve through the points
ax.set(xlabel="$x$", ylabel="$y$", zlabel="$z$",
       xticks=range(-20, 21, 10))          # ticks at -20, -10, ..., 20
# a transparent background lets the picture blend into the page
fig.savefig("lorenz.png", dpi=300, bbox_inches="tight", transparent=True)
plt.show()                                 # open a window with the figure
