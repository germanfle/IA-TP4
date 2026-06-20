# ================================================================================
# TP4 - Transformada de Hough
# Problema: Prototipo de Transformada de Hough para Rectas
# Utiliza NumPy y visualización con Matplotlib
# Materia: INF404 Inteligencia Artificial – Licenciatura en Informática - Siglo 21
# ================================================================================

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

#Guarda imágen
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

#1. Imagen sintética con bordes
def crear_imagen_con_lineas():
    img = np.zeros((200, 200), dtype=np.uint8)
    # Línea horizontal (y=60)
    for x in range(30, 170):
        img[60, x] = 1
    # Línea oblicua (y = x/2 + 20)
    for x in range(20, 180):
        y = int(x / 2 + 20)
        if 0 <= y < 200:
            img[y, x] = 1
    # Línea diagonal (y = -x + 180)
    for x in range(0, 180):
        y = -x + 180
        if 0 <= y < 200:
            img[y, x] = 1
    return img

#2. Transformada de Hough
def hough_lineas(img, n_thetas=180):
    """
    ρ = x·cos(θ) + y·sin(θ),  θ ∈ [0°, 180°)
    Acumulador de votos en espacio (θ, ρ)
    """
    filas, cols = img.shape
    diagonal = int(np.ceil(np.sqrt(filas**2 + cols**2)))
    thetas = np.linspace(0, np.pi, n_thetas, endpoint=False)
    rhos   = np.arange(-diagonal, diagonal + 1)
    acumulador = np.zeros((len(rhos), n_thetas), dtype=np.int32)
    ys, xs = np.nonzero(img)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    for x, y in zip(xs, ys):
        rho_vals = x * cos_t + y * sin_t
        rho_idxs = np.round(rho_vals + diagonal).astype(int)
        for t_idx, r_idx in enumerate(rho_idxs):
            if 0 <= r_idx < len(rhos):
                acumulador[r_idx, t_idx] += 1
    return acumulador, thetas, rhos

#3. Picos del acumulador
def extraer_picos(acumulador, n_picos=3):
    acu = acumulador.copy()
    picos = []
    for _ in range(n_picos):
        idx = np.unravel_index(np.argmax(acu), acu.shape)
        picos.append(idx)
        r0, t0 = idx
        acu[max(0,r0-10):r0+11, max(0,t0-10):t0+11] = 0
    return picos

def dibujar_linea(ax, rho, theta, color, label):
    a, b = np.cos(theta), np.sin(theta)
    x0, y0 = a*rho, b*rho
    ax.plot([x0+1000*(-b), x0-1000*(-b)],
            [y0+1000*a,    y0-1000*a], color=color, lw=1.8, label=label)

#4. Visualización
def main():
    img = crear_imagen_con_lineas()
    acumulador, thetas, rhos = hough_lineas(img)
    picos = extraer_picos(acumulador, n_picos=3)
    colores = ['cyan', 'lime', 'yellow']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Transformada de Hough – Detección de Rectas", fontsize=14, fontweight='bold')

    axes[0].imshow(img, cmap='gray', origin='upper')
    axes[0].set_title("Imagen de entrada\n(bordes sintéticos)")
    axes[0].set_xlabel("x (columnas)"); axes[0].set_ylabel("y (filas)")

    im = axes[1].imshow(acumulador, cmap='hot', origin='lower',
               extent=[np.degrees(thetas[0]), np.degrees(thetas[-1]), rhos[0], rhos[-1]],
               aspect='auto')
    axes[1].set_title("Espacio de Hough\n(acumulador θ–ρ)")
    axes[1].set_xlabel("θ (grados)"); axes[1].set_ylabel("ρ (píxeles)")
    plt.colorbar(im, ax=axes[1], label='Votos')
    for i, (r_idx, t_idx) in enumerate(picos):
        axes[1].plot(np.degrees(thetas[t_idx]), rhos[r_idx],
                     'x', color=colores[i], ms=12, mew=2)

    axes[2].imshow(img, cmap='gray', origin='upper')
    axes[2].set_title("Líneas detectadas")
    axes[2].set_xlabel("x (columnas)"); axes[2].set_ylabel("y (filas)")
    axes[2].set_xlim(0, img.shape[1]); axes[2].set_ylim(img.shape[0], 0)
    for i, (r_idx, t_idx) in enumerate(picos):
        dibujar_linea(axes[2], rhos[r_idx], thetas[t_idx], colores[i],
                      f"Recta {i+1}: ρ={rhos[r_idx]:.0f}, θ={np.degrees(thetas[t_idx]):.1f}°")
    axes[2].legend(loc='lower right', fontsize=7)

    plt.tight_layout()
    out = os.path.join(SCRIPT_DIR, "hough_lineas_resultado.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"OK imagen guardada en: {out}")

    print("\nPicos detectados:")
    for i, (r_idx, t_idx) in enumerate(picos):
        print(f"  Recta {i+1}: theta={np.degrees(thetas[t_idx]):.1f}°, "
              f"rho={rhos[r_idx]:.0f} px, votos={acumulador[r_idx, t_idx]}")

if __name__ == "__main__":
    main()
