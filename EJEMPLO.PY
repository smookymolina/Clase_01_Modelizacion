import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0, 2*np.pi, 400)
y = np.sin(t)

plt.plot(t, y, 'b-', linewidth=2)
plt.title("Prueba Matplotlib: sin(t)")
plt.xlabel("t [rad]")
plt.ylabel("y")
plt.grid(True, alpha=0.3)
plt.show()