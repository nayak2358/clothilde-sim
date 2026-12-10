import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 1, 100)
y = np.linspace(0, 1, 100)

X, Y = np.meshgrid(x, y)

v = 1
# Z = v * np.cos(2 * np.pi * X) 
# Z = v * np.sin(np.pi * Y)

Z =  v * np.cos(2 * np.pi * X) * np.sin(np.pi * Y)

fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X, Y, Z, cmap='viridis')

ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.set_title(r'$z=v\cos(2\pi x)\sin(\pi y)$')

plt.show()