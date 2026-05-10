# Question 1: Optimization Using Gradient Descent
# f(x, y) = (x - 3)^2 + (y + 2)^2

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Part (a): Partial derivative with respect to x
# f(x, y) = (x - 3)^2 + (y + 2)^2
# df/dx = 2 * (x - 3)
# ============================================================

# Part (b): Partial derivative with respect to y
# f(x, y) = (x - 3)^2 + (y + 2)^2
# df/dy = 2 * (y + 2)
# ============================================================

# the function f(x, y)
def my_function(x, y):
    result = (x - 3) ** 2 + (y + 2) ** 2
    return result

# partial derivative with respect to x
def derivative_x(x, y):
    dx = 2 * (x - 3)
    return dx

# partial derivative with respect to y
def derivative_y(x, y):
    dy = 2 * (y + 2)
    return dy

# ============================================================
# Part (c): Gradient Descent from scratch
# ============================================================

# starting point
x = 0.0
y = 0.0

# learning rate
lr = 0.1

# number of steps
num_steps = 50

# lists to store values for plotting
x_list = []
y_list = []
loss_list = []

print("Starting Gradient Descent")
print("Starting point: x =", x, ", y =", y)
print("Learning rate:", lr)
print("Number of steps:", num_steps)
print("=" * 50)

# run gradient descent
for i in range(num_steps):
    # calculate current loss
    loss = my_function(x, y)

    # save values
    x_list.append(x)
    y_list.append(y)
    loss_list.append(loss)

    # calculate gradients
    grad_x = derivative_x(x, y)
    grad_y = derivative_y(x, y)

    # update x and y
    x = x - lr * grad_x
    y = y - lr * grad_y

    # print every 5 steps
    if i % 5 == 0:
        print("Step", i, ": x =", round(x, 4), ", y =", round(y, 4), ", loss =", round(loss, 4))

# final values
final_loss = my_function(x, y)
print("=" * 50)
print("Final result after", num_steps, "steps:")
print("x =", round(x, 4))
print("y =", round(y, 4))
print("Minimum value of f(x,y) =", round(final_loss, 6))
print("Expected minimum at x = 3, y = -2, f = 0")

# ============================================================
# Part (d): Plotting the results
# ============================================================

# Plot 1: Loss curve
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(range(len(loss_list)), loss_list, color='blue', linewidth=2)
plt.xlabel("Step Number")
plt.ylabel("Loss (f(x,y))")
plt.title("Loss Curve During Gradient Descent")
plt.grid(True)

# Plot 2: Optimization trajectory on contour plot
plt.subplot(1, 2, 2)

# make a grid for contour plot
x_range = np.linspace(-1, 5, 100)
y_range = np.linspace(-5, 2, 100)
X, Y = np.meshgrid(x_range, y_range)
Z = (X - 3) ** 2 + (Y + 2) ** 2

# draw contour
plt.contour(X, Y, Z, levels=20, cmap='viridis')
plt.colorbar(label='f(x,y)')

# draw the path
plt.plot(x_list, y_list, 'r.-', markersize=8, linewidth=1.5, label='GD Path')
plt.plot(x_list[0], y_list[0], 'go', markersize=12, label='Start')
plt.plot(x_list[-1], y_list[-1], 'r*', markersize=15, label='End')

plt.xlabel("x")
plt.ylabel("y")
plt.title("Gradient Descent Trajectory")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("question1_plots.png", dpi=150)
plt.show()

print("Plot saved as question1_plots.png")
