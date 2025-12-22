# ============================================================
# Modelización en Ingeniería Aeroespacial - Clase 1
# Ejemplo: Cohete vertical 1D + Calibración del parámetro k = CdA/m
#
# Flujo: físico -> matemático -> computacional -> ajuste -> interpretación
#
# Autor: Ing. Jair Molina Arce - Modelización Aeroespacial
# Fecha: Junio 2024
# ============================================================

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

# (Opcional) SciPy será útil en clases posteriores (ODE/optimización)
# import scipy as sp


# ----------------------------
# Utilidades
# ----------------------------
def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def format_si(x: float, unit: str = "") -> str:
    """Formato simple para imprimir valores con unidades."""
    return f"{x:.6g} {unit}".strip()


# ----------------------------
# Modelo del cohete (1D vertical)
# ----------------------------
def simulate_rocket_euler(
    t: np.ndarray,
    params: dict,
    h0: float = 0.0,
    v0: float = 0.0,
    clamp_to_ground: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simula el cohete con integración explícita de Euler (didáctico).

    Estados:
        h(t) = altura [m]
        v(t) = velocidad [m/s]

    Ecuaciones:
        dh/dt = v
        dv/dt = (T/m) - g - 0.5*rho*k*v*|v|
        donde k = CdA/m  [m^2/kg]

    Nota importante:
    En este script T ya se interpreta como "aceleración por empuje" (T/m) [m/s^2]
    para evitar meter masa explícita en Clase 1.
    """
    # Parámetros
    g: float = params["g"]           # [m/s^2]
    rho: float = params["rho"]       # [kg/m^3]
    T_acc: float = params["T_acc"]   # [m/s^2]  (equivale a T/m)
    t_burn: float = params["t_burn"] # [s]
    k: float = params["k"]           # [m^2/kg]
    h_min: float = params.get("h_min", 0.0)

    # Preparación
    dt = float(t[1] - t[0])
    n = len(t)

    h = np.zeros(n, dtype=float)
    v = np.zeros(n, dtype=float)
    a = np.zeros(n, dtype=float)

    h[0] = h0
    v[0] = v0

    for i in range(n - 1):
        ti = float(t[i])

        # Empuje tipo ON/OFF
        thrust_acc = T_acc if ti <= t_burn else 0.0

        # Arrastre cuadrático: D/m = 0.5*rho*k*v|v|
        drag_acc = 0.5 * rho * k * v[i] * abs(v[i])

        # Aceleración total
        a[i] = thrust_acc - g - drag_acc

        # Euler explícito
        v[i + 1] = v[i] + a[i] * dt
        h[i + 1] = h[i] + v[i] * dt

        # Opcional: evitar alturas negativas (suelo)
        if clamp_to_ground and h[i + 1] < h_min:
            h[i + 1] = h_min
            v[i + 1] = 0.0

    # Último punto de aceleración (aprox. igual al penúltimo)
    a[-1] = a[-2]

    return h, v, a


# ----------------------------
# Generación de "datos" sintéticos
# ----------------------------
def generate_synthetic_measurements(
    t: np.ndarray,
    true_params: dict,
    noise_std_h: float = 2.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Genera datos sintéticos de altura (como si fueran mediciones de sensor).
    - h_true: altura "real" (del modelo)
    - h_meas: altura con ruido gaussiano
    """
    rng = np.random.default_rng(seed)
    h_true, _, _ = simulate_rocket_euler(t, true_params)
    h_meas = h_true + rng.normal(0.0, noise_std_h, size=h_true.shape)
    return h_true, h_meas


# ----------------------------
# Calibración del parámetro k (grid search)
# ----------------------------
def fit_k_grid_search(
    t: np.ndarray,
    base_params: dict,
    h_meas: np.ndarray,
    k_candidates: np.ndarray,
) -> dict:
    """
    Ajusta k por búsqueda en rejilla:
    - Simula el modelo para cada k
    - Evalúa RMSE entre h_meas y h_hat
    - Devuelve el mejor k y métricas
    """
    best = {
        "k": None,
        "rmse": np.inf,
        "h_hat": None,
    }
    errors = np.zeros_like(k_candidates, dtype=float)

    for idx, k in enumerate(k_candidates):
        params = dict(base_params)
        params["k"] = float(k)

        h_hat, _, _ = simulate_rocket_euler(t, params)
        e = rmse(h_meas, h_hat)
        errors[idx] = e

        if e < best["rmse"]:
            best["k"] = float(k)
            best["rmse"] = float(e)
            best["h_hat"] = h_hat

    best["k_candidates"] = k_candidates
    best["errors"] = errors
    return best


# ----------------------------
# Main (lo que correrás en clase)
# ----------------------------
def main():
    # ============
    # 1) Tiempo
    # ============
    t_end = 12.0
    dt = 0.01
    t = np.arange(0.0, t_end + dt, dt)

    # ============
    # 2) Parámetros base del modelo
    # ============
    # T_acc es (T/m) (aceleración equivalente del empuje) en [m/s^2].
    base_params = {
        "g": 9.81,       # [m/s^2]
        "rho": 1.225,    # [kg/m^3] densidad a nivel del mar (constante aquí)
        "T_acc": 35.0,   # [m/s^2] empuje efectivo por masa (didáctico)
        "t_burn": 2.2,   # [s]
        "k": 0.0,        # [m^2/kg] se ajusta
        "h_min": 0.0,    # [m]
    }

    # ============
    # 3) "Verdad" para generar mediciones (simulando experimento)
    # ============
    true_params = dict(base_params)
    true_params["k"] = 0.015  # [m^2/kg] valor ejemplo

    # Ruido de medición del sensor de altura
    noise_std_h = 2.0  # [m]
    h_true, h_meas = generate_synthetic_measurements(
        t, true_params, noise_std_h=noise_std_h, seed=7
    )

    # ============
    # 4) Ajuste de k por rejilla
    # ============
    k_candidates = np.linspace(0.0, 0.05, 251)  # rango y resolución
    fit = fit_k_grid_search(t, base_params, h_meas, k_candidates)

    k_hat = fit["k"]
    rmse_hat = fit["rmse"]
    h_hat = fit["h_hat"]
    errors = fit["errors"]

    # ============
    # 5) Reporte en terminal (para tu clase)
    # ============
    print("\n================= CLASE 1: CALIBRACIÓN =================")
    print("Modelo: cohete vertical 1D con arrastre cuadrático (Euler didáctico)")
    print("Parámetro a estimar: k = CdA/m  [m^2/kg]")
    print("---------------------------------------------------------")
    print(f"Ruido del sensor (altura): sigma = {format_si(noise_std_h, 'm')}")
    print(f"Valor verdadero usado para generar datos: k_true = {format_si(true_params['k'], 'm^2/kg')}")
    print(f"Valor estimado (mejor ajuste):          k_hat  = {format_si(k_hat, 'm^2/kg')}")
    print(f"Error (RMSE en altura):                 RMSE   = {format_si(rmse_hat, 'm')}")
    print("---------------------------------------------------------")
    print("Interpretación física:")
    print("- k grande  -> mayor arrastre efectivo por unidad de masa (cohete 'frenado').")
    print("- k pequeño -> menor arrastre efectivo por unidad de masa (vuelo más 'limpio').")
    print("=========================================================\n")

    # ============
    # 6) Gráficas
    # ============
    # Gráfica 1: Altura vs tiempo (datos vs modelo)
    plt.figure()
    plt.plot(t, h_meas, label="Altura medida (con ruido)", linewidth=1)
    plt.plot(t, h_true, label="Altura verdadera (referencia)", linewidth=2)
    plt.plot(t, h_hat, label="Modelo calibrado", linewidth=2)
    plt.xlabel("Tiempo [s]")
    plt.ylabel("Altura [m]")
    plt.title("Cohete vertical 1D: datos vs modelo calibrado")
    plt.grid(True)
    plt.legend()

    # Gráfica 2: Costo RMSE vs k
    plt.figure()
    plt.plot(k_candidates, errors, linewidth=2)
    plt.xlabel("k = CdA/m  [m^2/kg]")
    plt.ylabel("RMSE de altura [m]")
    plt.title("Función de costo: error vs parámetro k")
    plt.grid(True)

    plt.show()

    # ============
    # 7) (Opcional) Tips rápidos para variar en clase
    # ============
    # - Cambia noise_std_h a 8.0 y mira cómo se "aplana" el mínimo.
    # - Cambia t_burn a 1.5 o 3.0 y comenta identificabilidad.
    # - Ajusta rango/resolución de k_candidates.


if __name__ == "__main__":
    main()
