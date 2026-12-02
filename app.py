"""
Simulador de vibraciones y resonancia en la suspensión de un automóvil
Modelo masa-resorte-amortiguador resuelto con Runge-Kutta de cuarto orden (RK4)

"""
import numpy as np
import matplotlib.pyplot as plt

ESCENARIOS = {
    "Vibración libre": "libre",
    "Fuerza armónica": "armonica",
    "Carretera sinusoidal (excitación de base)": "carretera",
}


# ----------------------------------------------------------------------
# 1. Parámetros dinámicos
# ----------------------------------------------------------------------
def parametros(m, k, zeta):
    wn = np.sqrt(k / m)
    return {
        "wn": wn,                               # rad/s
        "fn": wn / (2 * np.pi),                 # Hz
        "Tn": 2 * np.pi / wn,                   # s
        "c": 2 * zeta * np.sqrt(k * m),         # N·s/m
        "wd": wn * np.sqrt(1 - zeta**2),        # rad/s (zeta < 1)
    }


# ----------------------------------------------------------------------
# 2. Excitación y sistema diferencial  Y' = f(t, Y),  Y = [x, v]
# ----------------------------------------------------------------------
def fuerza(t, escenario, m, F0, A, omega):
    if escenario == "armonica":
        return F0 * np.sin(omega * t)
    if escenario == "carretera":
        # y_r = A sen(wt)  ->  F_eq = -m*y_r'' = m A w^2 sen(wt)
        return m * A * omega**2 * np.sin(omega * t)
    return 0.0


def sistema(m, c, k, escenario, F0=0.0, A=0.0, omega=0.0):
    def f(t, Y):
        x, v = Y[0], Y[1]
        a = (fuerza(t, escenario, m, F0, A, omega) - c * v - k * x) / m
        return np.array([v, a])
    return f


# ----------------------------------------------------------------------
# 3. Integrador RK4 (paso fijo). Y0 puede ser (2,) o (2, n) para barridos
# ----------------------------------------------------------------------
def rk4(f, t0, tf, h, y0):
    n = int(round((tf - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y = np.asarray(y0, dtype=float)
    Y = np.empty((n + 1,) + y.shape)
    Y[0] = y
    for i in range(n):
        ti = t[i]
        k1 = f(ti, y)
        k2 = f(ti + h / 2, y + h * k1 / 2)
        k3 = f(ti + h / 2, y + h * k2 / 2)
        k4 = f(ti + h, y + h * k3)
        y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        Y[i + 1] = y
    return t, Y


# ----------------------------------------------------------------------
# 4. Soluciones teóricas
# ----------------------------------------------------------------------
def solucion_libre(t, x0, v0, zeta, wn):
    wd = wn * np.sqrt(1 - zeta**2)
    C1 = x0
    C2 = (v0 + zeta * wn * x0) / wd
    return np.exp(-zeta * wn * t) * (C1 * np.cos(wd * t) + C2 * np.sin(wd * t))


def amplitud_teorica(r, zeta, escenario):
    """Amplitud estacionaria normalizada: X/(F0/k) o X/A."""
    den = np.sqrt((1 - r**2) ** 2 + (2 * zeta * r) ** 2)
    return r**2 / den if escenario == "carretera" else 1 / den


# ----------------------------------------------------------------------
# 5. Barrido de frecuencias con RK4 (vectorizado)
# ----------------------------------------------------------------------
def barrido_frecuencias(m, k, zeta, escenario, F0, A, h, n_f=60):
    p = parametros(m, k, zeta)
    freqs = np.linspace(0.2 * p["fn"], 3.0 * p["fn"], n_f)
    w = 2 * np.pi * freqs
    ventana = 2.0 / freqs[0]                         # >= 2 periodos del más lento
    tf = 10.0 / (zeta * p["wn"]) + ventana           # transitorio ~ e^-10
    h = min(h, 0.01)
    f = sistema(m, p["c"], k, escenario, F0, A, w)
    t, Y = rk4(f, 0.0, tf, h, np.zeros((2, n_f)))
    mask = t >= tf - ventana
    amp = np.max(np.abs(Y[mask, 0, :]), axis=0)
    norm = amp / (F0 / k) if escenario == "armonica" else amp / A
    return freqs, norm, p


# ----------------------------------------------------------------------
# 6. Interfaz Streamlit
# ----------------------------------------------------------------------
def main():
    import streamlit as st

    st.set_page_config(page_title="Suspensión RK4", page_icon="🚗", layout="wide")
    st.title("🚗 Simulador de vibraciones y resonancia en la suspensión")
    st.caption(
        "Modelo masa–resorte–amortiguador de 1 grado de libertad · "
        "m·x'' + c·x' + k·x = F(t) · Solución numérica con Runge-Kutta de 4.º orden. "
        "Modelo académico simplificado."
    )

    # ---------------- Barra lateral ----------------
    sb = st.sidebar
    sb.header("Escenario")
    nombre = sb.selectbox("Tipo de excitación", list(ESCENARIOS))
    esc = ESCENARIOS[nombre]

    sb.header("Sistema")
    m = sb.number_input("Masa equivalente m (kg)", 50.0, 5000.0, 300.0, 10.0)
    k = sb.number_input("Rigidez k (N/m)", 1000.0, 200000.0, 18000.0, 500.0)
    zeta = sb.slider("Razón de amortiguamiento ζ", 0.02, 0.99, 0.25, 0.01)

    sb.header("Condiciones iniciales")
    x0 = sb.number_input("x₀ (m)", -0.5, 0.5, 0.05 if esc == "libre" else 0.0, 0.01)
    v0 = sb.number_input("v₀ (m/s)", -5.0, 5.0, 0.0, 0.1)

    F0, A, f_exc = 0.0, 0.0, 1.0
    if esc == "armonica":
        sb.header("Fuerza externa")
        F0 = sb.number_input("Amplitud F₀ (N)", 1.0, 20000.0, 500.0, 50.0)
        f_exc = sb.number_input("Frecuencia f (Hz)", 0.05, 20.0, 1.0, 0.05)
    elif esc == "carretera":
        sb.header("Perfil de la carretera")
        A = sb.number_input("Amplitud A (m)", 0.001, 0.2, 0.03, 0.005, format="%.3f")
        f_exc = sb.number_input("Frecuencia f (Hz)", 0.05, 20.0, 1.0, 0.05)
    omega = 2 * np.pi * f_exc

    sb.header("Numérico")
    tf = sb.number_input("Tiempo final (s)", 1.0, 120.0, 10.0, 1.0)
    h = sb.select_slider("Paso Δt (s)", [0.0025, 0.005, 0.01, 0.02, 0.05], value=0.01)

    # ---------------- Parámetros derivados ----------------
    p = parametros(m, k, zeta)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("ωₙ (rad/s)", f"{p['wn']:.3f}")
    c2.metric("fₙ (Hz)", f"{p['fn']:.3f}")
    c3.metric("Tₙ (s)", f"{p['Tn']:.3f}")
    c4.metric("c (N·s/m)", f"{p['c']:.1f}")
    c5.metric("r = f/fₙ", f"{f_exc / p['fn']:.3f}" if esc != "libre" else "—")

    if p["wn"] * h > 0.3:
        st.warning("El paso Δt es grande respecto al período natural; reduce Δt para mayor precisión.")

    # ---------------- Simulación ----------------
    f = sistema(m, p["c"], k, esc, F0, A, omega)
    t, Y = rk4(f, 0.0, tf, h, [x0, v0])
    x, v = Y[:, 0], Y[:, 1]
    a_rel = np.array([f(ti, yi)[1] for ti, yi in zip(t, Y)])
    a_abs = (-p["c"] * v - k * x) / m          # aceleración absoluta de la masa

    tab1, tab2, tab3 = st.tabs(["📈 Respuesta temporal", "🎯 Curva de frecuencia", "✅ Validación"])

    # ---- Pestaña 1 ----
    with tab1:
        m1, m2, m3 = st.columns(3)
        m1.metric("Máx |x| (m)", f"{np.max(np.abs(x)):.4f}")
        m2.metric("Máx |v| (m/s)", f"{np.max(np.abs(v)):.4f}")
        if esc == "carretera":
            m3.metric("Máx |a| absoluta (m/s²)", f"{np.max(np.abs(a_abs)):.3f}")
        else:
            m3.metric("Máx |a| (m/s²)", f"{np.max(np.abs(a_rel)):.3f}")

        fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
        ax[0].plot(t, x, label="RK4", color="tab:blue")
        if esc == "libre":
            ax[0].plot(t, solucion_libre(t, x0, v0, zeta, p["wn"]), "--",
                       color="tab:red", label="Analítica")
        ax[0].set_ylabel("x (m)")
        ax[0].legend()
        ax[1].plot(t, v, color="tab:green")
        ax[1].set_ylabel("v (m/s)")
        ax[2].plot(t, a_rel, color="tab:orange", label="relativa")
        if esc == "carretera":
            ax[2].plot(t, a_abs, color="tab:purple", label="absoluta (masa)")
            ax[2].legend()
        ax[2].set_ylabel("a (m/s²)")
        ax[2].set_xlabel("t (s)")
        for axi in ax:
            axi.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        if esc == "carretera":
            st.caption(
                "x es el desplazamiento **relativo** a la carretera. "
                "La sensación de confort depende de la aceleración **absoluta** de la masa."
            )

        # Amplitud estacionaria numérica vs teórica
        if esc != "libre":
            t_trans = 8.0 / (zeta * p["wn"])
            if tf >= t_trans + 2.0 / f_exc:
                mask = t >= tf - 2.0 / f_exc
                X_num = np.max(np.abs(x[mask]))
                r = f_exc / p["fn"]
                base = (F0 / k) if esc == "armonica" else A
                X_teo = base * amplitud_teorica(r, zeta, esc)
                s1, s2, s3 = st.columns(3)
                s1.metric("Amplitud estacionaria RK4 (m)", f"{X_num:.5f}")
                s2.metric("Amplitud teórica (m)", f"{X_teo:.5f}")
                s3.metric("Error relativo", f"{abs(X_num - X_teo) / X_teo * 100:.3f} %")
            else:
                st.info(
                    f"Para comparar la amplitud estacionaria, aumenta el tiempo final "
                    f"a más de {t_trans + 2.0 / f_exc:.1f} s (el transitorio debe extinguirse)."
                )

    # ---- Pestaña 2 ----
    with tab2:
        if esc == "libre":
            st.info("Selecciona *Fuerza armónica* o *Carretera sinusoidal* para ver la resonancia.")
        else:
            freqs, norm, _ = barrido_frecuencias(m, k, zeta, esc, F0, A, h)
            r_f = freqs / p["fn"]
            r_fino = np.linspace(r_f[0], r_f[-1], 600)
            teo = amplitud_teorica(r_fino, zeta, esc)
            fig2, ax2 = plt.subplots(figsize=(10, 4.5))
            ax2.plot(r_fino, teo, color="tab:red", label="Teoría (régimen estacionario)")
            ax2.plot(r_f, norm, "o", ms=4, color="tab:blue", label="Barrido RK4")
            ax2.axvline(1.0, color="gray", ls=":", label="r = 1")
            ax2.axvline(f_exc / p["fn"], color="tab:green", ls="--", label="Frecuencia actual")
            ax2.set_xlabel("r = ω/ωₙ")
            ax2.set_ylabel("X / (F₀/k)" if esc == "armonica" else "X / A")
            ax2.set_title("Curva de respuesta en frecuencia")
            ax2.grid(alpha=0.3)
            ax2.legend()
            fig2.tight_layout()
            st.pyplot(fig2)
            i = int(np.argmax(norm))
            st.write(
                f"**Pico numérico:** {norm[i]:.3f} en f ≈ {freqs[i]:.3f} Hz "
                f"(r ≈ {r_f[i]:.2f}). **fₙ = {p['fn']:.3f} Hz.**"
            )
            if esc == "carretera":
                st.caption(
                    "Con excitación de base el máximo ocurre en r = 1/√(1−2ζ²) > 1 "
                    "y no coincide exactamente con fₙ."
                )

    # ---- Pestaña 3 ----
    with tab3:
        st.markdown(
            "Se compara RK4 con la solución analítica de **vibración libre** con los "
            "parámetros actuales (m, k, ζ, x₀, v₀) y distintos pasos Δt."
        )
        if x0 == 0 and v0 == 0:
            st.info("Con x₀ = 0 y v₀ = 0 la solución libre es nula; define una condición inicial.")
        else:
            filas, previo = [], None
            for hh in [0.02, 0.01, 0.005, 0.0025]:
                tt, YY = rk4(sistema(m, p["c"], k, "libre"), 0.0, tf, hh, [x0, v0])
                err = float(np.max(np.abs(YY[:, 0] - solucion_libre(tt, x0, v0, zeta, p["wn"]))))
                filas.append({
                    "Δt (s)": hh,
                    "E_max (m)": f"{err:.3e}",
                    "E_prev / E": "—" if previo is None else f"{previo / err:.1f}",
                })
                previo = err
            st.dataframe(filas, hide_index=True, use_container_width=True)
            st.caption(
                "Al reducir Δt a la mitad, el error debería dividirse aproximadamente por 16 "
                "(error global O(h⁴))."
            )


if __name__ == "__main__":
    main()


C:\users\jhosu\.local\bin\python3.15.exe -m pip install -r requirements.txt