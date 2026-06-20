# ================================================================================
# TP4 - Transformada de Hough
# Problema: Prototipo de Transformada de Hough para Circunferencias
# Radio R conocido (caso del aro C del block de motor)
# Utiliza NumPy y visualización con Matplotlib
# Materia: INF404 Inteligencia Artificial – Licenciatura en Informática - Siglo 21
# ================================================================================

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

#Guarda imágen
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

#1. Imagen sintética: aro circular sobre fondo
def crear_imagen_con_circulo(filas=200, cols=200, cx=110, cy=90, R=55, grosor=2):
    """
    Simula la imagen binarizada del aro C del block de motor.
    Solo el borde del círculo (detección de bordes ya aplicada).
    Se agrega ruido para simular condiciones reales.
    """
    img = np.zeros((filas, cols), dtype=np.uint8)
    for theta in np.linspace(0, 2*np.pi, 2000):
        for dr in range(-grosor, grosor+1):
            x = int(round(cx + (R+dr)*np.cos(theta)))
            y = int(round(cy + (R+dr)*np.sin(theta)))
            if 0 <= x < cols and 0 <= y < filas:
                img[y, x] = 1
    # Ruido aleatorio leve
    rng = np.random.default_rng(42)
    ruido = rng.random((filas, cols)) < 0.015
    img[ruido] = 1
    return img

#2. Transformada de Hough para circunferencias con R conocido
def hough_circulos(img, R, n_thetas=360):
    """
    Para cada punto de borde (x,y), todos los posibles centros (x0,y0)
    del círculo de radio R que lo contiene se ubican en la circunferencia:
        x0 = x ± R·cos(φ)
        y0 = y ± R·sin(φ)
    Se acumula un voto en cada (x0, y0) del acumulador.

    Con R conocido, el acumulador es 2D → espacio (x0, y0).
    """
    filas, cols = img.shape
    acumulador = np.zeros((filas, cols), dtype=np.int32)
    ys, xs = np.nonzero(img)
    phis = np.linspace(0, 2*np.pi, n_thetas, endpoint=False)
    cos_phi = np.cos(phis)
    sin_phi = np.sin(phis)

    for x, y in zip(xs, ys):
        x0s = np.round(x - R * cos_phi).astype(int)
        y0s = np.round(y - R * sin_phi).astype(int)
        mask = (x0s >= 0) & (x0s < cols) & (y0s >= 0) & (y0s < filas)
        np.add.at(acumulador, (y0s[mask], x0s[mask]), 1)

    return acumulador

#3. Visualización
def main():
    R_real = 55
    cx_real, cy_real = 110, 90
    img = crear_imagen_con_circulo(cx=cx_real, cy=cy_real, R=R_real)

    acumulador = hough_circulos(img, R=R_real)

    #Centro detectado = máximo del acumulador
    idx = np.unravel_index(np.argmax(acumulador), acumulador.shape)
    cy_det, cx_det = idx
    votos_max = acumulador[idx]

    print(f"Centro real:     ({cx_real}, {cy_real})")
    print(f"Centro detectado:({cx_det}, {cy_det})")
    print(f"Error:           Δx={abs(cx_det-cx_real)}, Δy={abs(cy_det-cy_real)} píxeles")
    print(f"Votos en pico:   {votos_max}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Transformada de Hough – Detección de Circunferencias (R conocido)",
                 fontsize=13, fontweight='bold')

    #3.1. imagen entrada (bordes del aro)
    axes[0].imshow(img, cmap='gray', origin='upper')
    axes[0].set_title("Imagen de entrada\n(bordes del aro C)")
    axes[0].set_xlabel("x (columnas)"); axes[0].set_ylabel("y (filas)")

    #3.2: acumulador 2D
    im = axes[1].imshow(acumulador, cmap='hot', origin='upper')
    axes[1].set_title("Acumulador de Hough\n(espacio centro x₀–y₀)")
    axes[1].set_xlabel("x₀"); axes[1].set_ylabel("y₀")
    plt.colorbar(im, ax=axes[1], label='Votos')
    axes[1].plot(cx_det, cy_det, 'c+', ms=15, mew=2, label=f"Máx ({cx_det},{cy_det})")
    axes[1].legend(fontsize=8)

    #3.3: resultado - círculo detectado sobre imagen original
    axes[2].imshow(img, cmap='gray', origin='upper')
    circ_det  = plt.Circle((cx_det, cy_det),  R_real, color='cyan',  fill=False, lw=2,   label='Detectado')
    circ_real = plt.Circle((cx_real, cy_real), R_real, color='lime',  fill=False, lw=1.5, linestyle='--', label='Real')
    axes[2].add_patch(circ_det)
    axes[2].add_patch(circ_real)
    axes[2].plot(cx_det,  cy_det,  'c+', ms=12, mew=2)
    axes[2].plot(cx_real, cy_real, 'g+', ms=12, mew=2)
    axes[2].set_title("Circunferencia detectada\n(posición A del aro C)")
    axes[2].set_xlabel("x (columnas)"); axes[2].set_ylabel("y (filas)")
    axes[2].legend(loc='lower right', fontsize=8)
    axes[2].annotate(f"Centro A\n({cx_det},{cy_det})",
                     xy=(cx_det, cy_det), xytext=(cx_det+20, cy_det-25),
                     arrowprops=dict(arrowstyle='->', color='white'),
                     color='white', fontsize=8)

    plt.tight_layout()
    out = os.path.join(SCRIPT_DIR, "hough_circulos_resultado.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"OK imagen guardada en: {out}")

if __name__ == "__main__":
    main()
