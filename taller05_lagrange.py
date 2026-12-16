import numpy as np
import matplotlib.pyplot as plt


def lagrange(xs, ys, x):
    """Evalúa en x el polinomio de Lagrange de los puntos (xs[k], ys[k])."""
    n = len(xs)
    P = 0
    for k in range(n):
        L = 1
        for i in range(n):
            if i != k:
                L = L * (x - xs[i]) / (xs[k] - xs[i])
        P = P + ys[k] * L
    return P


# PARTE B: comprobación y errores para sqrt(2)
print('Comprobación 1:', lagrange([1, 2, 3], [1, 2, 2], 2.5))
print('Comprobación 2:', lagrange([1, 4, 9], [1, 2, 3], 2))
for nodos in ([1, 4, 9, 16], [0, 1, 4, 9], [1, 2.25, 4]):
    xs = np.array(nodos, dtype=float)
    error = abs(np.sqrt(2) - lagrange(xs, np.sqrt(xs), 2))
    print('Nodos:', nodos, 'Error:', f'{error:.6f}')

# GRÁFICA 1(a): polinomios base
xs = np.array([1, 4, 9], dtype=float)
x = np.linspace(0, 10, 400)
fig, ax = plt.subplots(figsize=(9, 5.5))
for k in range(3):
    ys = np.zeros(3)
    ys[k] = 1
    ax.plot(x, lagrange(xs, ys, x), label=f'L{k}(x)')
    ax.scatter(xs, ys, s=42, zorder=4)
ax.axhline(0, linewidth=0.7, color='gray')
ax.set(xlabel='x', ylabel='Valor de Lk(x)', title='Gráfica 1(a): polinomios base de Lagrange')
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig('grafica1a_bases.png', dpi=180)
plt.close(fig)

# GRÁFICA 1(b): sqrt(x), interpolación Lagrange y recta
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(x, np.sqrt(x), label='f(x) = sqrt(x)')
ax.plot(x, lagrange(xs, np.sqrt(xs), x), label='Lagrange con nodos 1, 4, 9')
ax.plot(x, 1 + (x - 1) / 3, label='Recta entre (1,1) y (4,2)', linestyle='--')
ax.scatter(xs, np.sqrt(xs), color='black', label='Datos de interpolación', zorder=5)
ax.set(xlabel='x', ylabel='y', title='Gráfica 1(b): aproximación de raíz cuadrada')
ax.set_ylim(-0.5, 4)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig('grafica1b_raiz.png', dpi=180)
plt.close(fig)

# GRÁFICA 2: Runge y Chebyshev
f = lambda x: 1 / (1 + x**2)
x = np.linspace(-5, 5, 1001)
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(x, f(x), label='f(x) = 1/(1+x²)', linewidth=2)
for n in (4, 8, 12):
    xs = np.linspace(-5, 5, n + 1)
    y = lagrange(xs, f(xs), x)
    ax.plot(x, y, label=f'Equiespaciados, n={n}')
    print(f'Error máximo n={n}: {np.max(np.abs(f(x)-y)):.4f}')
    if n == 12:
        ax.scatter(xs, f(xs), s=22, color='black', label='Nodos n=12', zorder=5)
n = 12
k = np.arange(n + 1)
xs = 5 * np.cos((2*k + 1) * np.pi / (2*(n+1)))
y = lagrange(xs, f(xs), x)
ax.plot(x, y, '--', linewidth=2, label='Chebyshev, n=12')
print(f'Error máximo Chebyshev n=12: {np.max(np.abs(f(x)-y)):.4f}')
ax.set(xlabel='x', ylabel='y', title='Gráfica 2: fenómeno de Runge y nodos de Chebyshev')
ax.set_ylim(-4, 2)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc='lower center')
fig.tight_layout()
fig.savefig('grafica2_runge_chebyshev.png', dpi=180)
plt.close(fig)