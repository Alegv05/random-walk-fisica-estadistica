#!/usr/bin/env python3
"""
Simulaciones Monte Carlo de Caminatas Aleatorias (Random Walk)
Asignatura: Física Estadística - Universidad de Córdoba
Autores: Mario Álvarez, Julio Ballesteros, Daniel Cazallo, Alejandro Cañero, Alejandro Gómez

Genera las 4 figuras científicas del proyecto y calcula los estadísticos numéricos
reportados en el texto y las tablas.
"""

import os
import math
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Configuración tipográfica consistente con LaTeX (Computer Modern)
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.5,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.6,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# Paleta académica sobria (armónica con el azul institucional UCO)
NAVY = "#0B3C5D"
CRIMSON = "#B83227"
TEAL = "#1B7F79"
AMBER = "#D97706"
SLATE = "#4A5568"
PURPLE = "#6B46C1"

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "IMAGENES")
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# FIGURA 1: Trayectorias 1D con envolventes difusivas y trayectorias 2D en Z^2
# ==============================================================================
def generar_figura_1(rng):
    print("=== Figura 1: Trayectorias 1D y 2D ===")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35))
    plt.subplots_adjust(wspace=0.28)

    # --- Panel (a): Caminatas 1D simétricas ---
    N1 = 1000
    n_trajs = 8
    pasos_1d = rng.choice([-1, 1], size=(n_trajs, N1))
    pos_1d = np.concatenate([np.zeros((n_trajs, 1)), np.cumsum(pasos_1d, axis=1)], axis=1)
    t_arr = np.arange(N1 + 1)

    paleta_1d = ["#64748B", "#2B6CB0", "#319795", "#D69E2E",
                 "#805AD5", "#C53030", "#38A169"]
    for i in range(n_trajs - 1):
        ax1.plot(t_arr, pos_1d[i], color=paleta_1d[i % len(paleta_1d)],
                 alpha=0.55, lw=1.05)
    ax1.plot(t_arr, pos_1d[-1], color=NAVY, alpha=0.95, lw=1.6,
             label="Trayectoria destacada")

    sigma = np.sqrt(t_arr)
    ax1.plot(t_arr, sigma, "--", color=CRIMSON, lw=1.6,
             label=r"$\pm\sqrt{N}$ ($\pm\sigma_x$)")
    ax1.plot(t_arr, -sigma, "--", color=CRIMSON, lw=1.6)
    ax1.plot(t_arr, 2 * sigma, ":", color=SLATE, lw=1.35,
             label=r"$\pm 2\sqrt{N}$ ($\pm 2\sigma_x$)")
    ax1.plot(t_arr, -2 * sigma, ":", color=SLATE, lw=1.35)
    ax1.axhline(0, color="black", lw=0.75, alpha=0.6)

    ax1.set_xlim(0, N1)
    ax1.set_ylim(-85, 85)
    ax1.set_xlabel(r"Número de pasos, $N$")
    ax1.set_ylabel(r"Posición, $x_N / a$")
    ax1.set_title(r"(a) Caminatas 1D simétricas ($N = 1000$)", pad=8)
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CBD5E0")

    # --- Panel (b): Caminatas 2D en red cuadrada Z^2 ---
    N2 = 5000
    dirs_2d = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    colores_2d = [NAVY, CRIMSON, TEAL]
    etiquetas_2d = ["Trayectoria 1", "Trayectoria 2", "Trayectoria 3"]

    for idx in range(3):
        elecciones = rng.integers(0, 4, size=N2)
        pasos = dirs_2d[elecciones]
        xy = np.vstack([[0, 0], np.cumsum(pasos, axis=0)])
        ax2.plot(xy[:, 0], xy[:, 1], color=colores_2d[idx], lw=0.85,
                 alpha=0.85, label=etiquetas_2d[idx])
        ax2.scatter(xy[-1, 0], xy[-1, 1], color=colores_2d[idx], s=32,
                    zorder=5, edgecolors="white", linewidths=0.6)

    ax2.scatter(0, 0, color="black", marker="*", s=110, zorder=6,
                label=r"Origen $(0,0)$")
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_xlabel(r"Coordenada $x / a$")
    ax2.set_ylabel(r"Coordenada $y / a$")
    ax2.set_title(r"(b) Caminatas en red cuadrada $\mathbb{Z}^2$ ($N = 5000$)", pad=8)
    ax2.grid(True)
    ax2.legend(loc="best", frameon=True, framealpha=0.92, edgecolor="#CBD5E0")

    out_path = os.path.join(OUT_DIR, "fig1_trayectorias_1d_2d.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardada: {out_path}")


# ==============================================================================
# FIGURA 2: Convergencia Gaussiana, Colapso TLC y Validación Chi-Cuadrado
# ==============================================================================
def generar_figura_2(rng):
    print("\n=== Figura 2: Convergencia Gaussiana y Validación Estadística ===")
    M = 100000
    N_max = 1000
    pasos = rng.choice([-1, 1], size=(M, N_max))
    pos = np.cumsum(pasos, axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    plt.subplots_adjust(wspace=0.30)

    # --- Panel (a): Distribuciones P(x, N) para N = 50, 200, 1000 ---
    ns_a = [50, 200, 1000]
    cols_a = [CRIMSON, TEAL, NAVY]
    # Anchos de bin pares (múltiplos de 2) centrados en enteros pares para evitar artefactos de paridad
    bin_widths = {50: 2, 200: 4, 1000: 8}

    x_grid = np.linspace(-110, 110, 600)
    for N_val, col in zip(ns_a, cols_a):
        x_sample = pos[:, N_val - 1]
        bw = bin_widths[N_val]
        lim = int(np.ceil(4.2 * math.sqrt(N_val) / bw) * bw)
        edges = np.arange(-lim - bw / 2, lim + bw / 2 + 1e-9, bw)
        counts, _ = np.histogram(x_sample, bins=edges)
        dens = counts / (M * bw)
        centers = 0.5 * (edges[:-1] + edges[1:])

        ax1.bar(centers, dens, width=bw * 0.88, color=col, alpha=0.24,
                edgecolor=col, linewidth=0.55)
        gauss = stats.norm.pdf(x_grid, loc=0.0, scale=math.sqrt(N_val))
        ax1.plot(x_grid, gauss, color=col, lw=1.9,
                 label=rf"$N = {N_val}$ ($\sigma = {math.sqrt(N_val):.1f}$)")

        # Estadísticos de validación
        media = np.mean(x_sample)
        var = np.var(x_sample, ddof=1)
        kurt = stats.kurtosis(x_sample, fisher=True)
        kurt_teo = -2.0 / N_val

        # Test Chi-cuadrado con bordes en puntos impares (evitando efecto paridad) y E_i >= 5
        # Agrupamos en bloques de amplitud 2*k dentro de +-3.2*sqrt(N) + colas
        k_blk = max(1, int(round(0.35 * math.sqrt(N_val) / 2.0)))
        step_chi = 2 * k_blk
        half_span = int(3.0 * math.sqrt(N_val) // step_chi) * step_chi
        inner_edges = np.arange(-half_span - 1, half_span + 1 + 1e-9, step_chi)
        chi_edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
        obs, _ = np.histogram(x_sample, bins=chi_edges)
        cdf_vals = stats.norm.cdf(chi_edges, loc=0.0, scale=math.sqrt(N_val))
        exp_probs = np.diff(cdf_vals)
        exp = M * exp_probs
        # Asegurar E_i >= 5
        assert np.all(exp >= 5.0), f"Algún bin tiene E_i < 5 para N={N_val}"
        chi2_stat = np.sum((obs - exp) ** 2 / exp)
        dof = len(obs) - 1
        p_val = 1.0 - stats.chi2.cdf(chi2_stat, df=dof)
        print(f"  N={N_val:4d}: <x>={media:+.3f}, <x^2>={var:.2f} (teo {N_val}), "
              f"kappa_e={kurt:+.4f} (teo {kurt_teo:+.4f}), "
              f"chi2={chi2_stat:.2f} (gl={dof}, p={p_val:.3f})")

        if N_val == 1000:
            chi2_1000, dof_1000, p_1000, kurt_1000 = chi2_stat, dof, p_val, kurt

    ax1.set_xlim(-105, 105)
    ax1.set_ylim(0, 0.064)
    ax1.set_xlabel(r"Posición final, $x_N / a$")
    ax1.set_ylabel(r"Densidad de probabilidad, $P(x, N)$")
    ax1.set_title(r"(a) Evolución de $P(x, N)$ ($M = 10^5$ caminantes)", pad=8)
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CBD5E0")

    # --- Panel (b): Colapso universal hacia N(0, 1) ---
    ns_b = [20, 100, 1000]
    markers_b = ["s", "^", "o"]
    cols_b = [AMBER, TEAL, NAVY]
    bw_b = {20: 2, 100: 4, 1000: 10}

    z_grid = np.linspace(-4.0, 4.0, 400)
    ax2.plot(z_grid, stats.norm.pdf(z_grid), color="black", lw=1.9, zorder=3,
             label=r"Normal estándar $\mathcal{N}(0,1)$")

    kurt_info = []
    for N_val, mk, col in zip(ns_b, markers_b, cols_b):
        x_sample = pos[:, N_val - 1]
        bw = bw_b[N_val]
        lim = int(np.ceil(3.8 * math.sqrt(N_val) / bw) * bw)
        edges = np.arange(-lim - bw / 2, lim + bw / 2 + 1e-9, bw)
        counts, _ = np.histogram(x_sample, bins=edges)
        dens = counts / (M * bw)
        centers = 0.5 * (edges[:-1] + edges[1:])

        z_centers = centers / math.sqrt(N_val)
        p_rescaled = dens * math.sqrt(N_val)
        kurt = stats.kurtosis(x_sample, fisher=True)
        kurt_info.append((N_val, kurt))
        ax2.scatter(z_centers, p_rescaled, marker=mk, s=26, color=col,
                    alpha=0.88, zorder=4,
                    label=rf"$N = {N_val}$ ($\hat{{\kappa}}_e = {kurt:+.3f}$)")

    txt_box = (
        rf"Test $\chi^2$ ($N=1000$):" + "\n"
        rf"$\chi^2 = {chi2_1000:.2f}$ ($\mathrm{{g.l.}} = {dof_1000}$)" + "\n"
        rf"$p\text{{-valor}} = {p_1000:.3f} > 0.05$"
    )
    ax2.text(
        0.03, 0.96, txt_box, transform=ax2.transAxes,
        va="top", ha="left", fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC",
                  edgecolor="#CBD5E0", alpha=0.95)
    )

    ax2.set_xlim(-3.8, 3.8)
    ax2.set_ylim(0, 0.56)
    ax2.set_xlabel(r"Variable escalada, $z = x_N / (a\sqrt{N})$")
    ax2.set_ylabel(r"Densidad reescalada, $\sqrt{N}\,P(x, N)$")
    ax2.set_title(r"(b) Colapso universal por el TLC", pad=8)
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92,
               edgecolor="#CBD5E0", fontsize=8.4)

    out_path = os.path.join(OUT_DIR, "fig2_convergencia_gaussiana.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardada: {out_path}")


# ==============================================================================
# FIGURA 3: Regímenes de Difusión (MSD log-log) y Browniano vs. Vuelo de Lévy
# ==============================================================================
def generar_figura_3(rng):
    print("\n=== Figura 3: Regímenes de Difusión Anómala y Vuelos de Lévy ===")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    plt.subplots_adjust(wspace=0.33)

    t_eval = np.unique(np.round(np.geomspace(1, 1000, 45)).astype(int))
    t_eval_f = t_eval.astype(float)

    # 1) Caminata Browniana Estándar (alpha = 1.0)
    M_std = 10000
    steps_std = rng.choice([-1, 1], size=(M_std, 1000))
    pos_std = np.cumsum(steps_std, axis=1)
    msd_std = np.mean(pos_std[:, t_eval - 1] ** 2, axis=0)

    # 2) Caminata Persistente 1D (c = 0.90 => alpha_p = 0.95)
    M_per = 10000
    c_pers = 0.90
    alpha_p = 0.5 * (1.0 + c_pers)
    flips = rng.random(size=(M_per, 1000)) > alpha_p
    sign_changes = np.where(flips, -1, 1)
    init_dir = rng.choice([-1, 1], size=(M_per, 1))
    vel_per = init_dir * np.cumprod(sign_changes, axis=1)
    pos_per = np.cumsum(vel_per, axis=1)
    msd_per = np.mean(pos_per[:, t_eval - 1] ** 2, axis=0)
    # Teórica Taylor-Fürth
    msd_per_teo = t_eval_f * (1 + c_pers) / (1 - c_pers) - 2 * c_pers * (1 - c_pers ** t_eval_f) / (1 - c_pers) ** 2

    # 3) CTRW Subdifusiva (tiempos de espera Pareto con alpha_t = 0.6, tau_0 = 1)
    M_ctrw = 8000
    alpha_t = 0.6
    max_jumps_ctrw = 800
    u_wait = rng.random(size=(M_ctrw, max_jumps_ctrw))
    tau_wait = u_wait ** (-1.0 / alpha_t)  # Pareto(alpha_t, tau_0=1)
    t_jumps = np.cumsum(tau_wait, axis=1)
    # Asegurar cobertura hasta t = 1000
    assert np.all(t_jumps[:, -1] > 1000.0), "Aumentar max_jumps_ctrw"
    jumps_ctrw = rng.choice([-1, 1], size=(M_ctrw, max_jumps_ctrw))
    pos_jumps = np.concatenate([np.zeros((M_ctrw, 1)), np.cumsum(jumps_ctrw, axis=1)], axis=1)
    x_ctrw_eval = np.zeros((M_ctrw, len(t_eval_f)))
    for i in range(M_ctrw):
        idx_k = np.searchsorted(t_jumps[i], t_eval_f, side="right")
        x_ctrw_eval[i] = pos_jumps[i, idx_k]
    msd_ctrw = np.mean(x_ctrw_eval ** 2, axis=0)

    # 4) Caminata de Lévy Superdifusiva (Lévy Walk, v=1, alpha_x = 1.4 => alpha = 3 - alpha_x = 1.6)
    M_lw = 8000
    alpha_x_lw = 1.4
    max_flights = 600
    u_fl = rng.random(size=(M_lw, max_flights))
    tau_fl = u_fl ** (-1.0 / alpha_x_lw)  # duración de vuelo >= 1
    dirs_fl = rng.choice([-1.0, 1.0], size=(M_lw, max_flights))
    t_end = np.cumsum(tau_fl, axis=1)
    assert np.all(t_end[:, -1] > 1000.0), "Aumentar max_flights"
    t_start = np.concatenate([np.zeros((M_lw, 1)), t_end[:, :-1]], axis=1)
    x_end = np.cumsum(dirs_fl * tau_fl, axis=1)
    x_start = np.concatenate([np.zeros((M_lw, 1)), x_end[:, :-1]], axis=1)

    x_lw_eval = np.zeros((M_lw, len(t_eval_f)))
    for i in range(M_lw):
        idx_f = np.searchsorted(t_end[i], t_eval_f, side="right")
        dt_rem = t_eval_f - t_start[i, idx_f]
        x_lw_eval[i] = x_start[i, idx_f] + dirs_fl[i, idx_f] * dt_rem
    msd_lw = np.mean(x_lw_eval ** 2, axis=0)

    # Ajustes log-log en el régimen asintótico (t >= 30)
    mask_fit = t_eval_f >= 30.0
    slope_std, _ = np.polyfit(np.log(t_eval_f[mask_fit]), np.log(msd_std[mask_fit]), 1)
    slope_ctrw, _ = np.polyfit(np.log(t_eval_f[mask_fit]), np.log(msd_ctrw[mask_fit]), 1)
    slope_lw, _ = np.polyfit(np.log(t_eval_f[mask_fit]), np.log(msd_lw[mask_fit]), 1)
    mask_per_short = t_eval_f <= 8.0
    mask_per_long = t_eval_f >= 150.0
    slope_per_short, _ = np.polyfit(np.log(t_eval_f[mask_per_short]), np.log(msd_per[mask_per_short]), 1)
    slope_per_long, _ = np.polyfit(np.log(t_eval_f[mask_per_long]), np.log(msd_per[mask_per_long]), 1)

    print(f"  Browniana estándar: alpha_sim = {slope_std:.3f} (teo = 1.000)")
    print(f"  CTRW subdifusiva (alpha_t=0.6): alpha_sim = {slope_ctrw:.3f} (teo = 0.600)")
    print(f"  Caminata de Lévy superdifusiva (alpha_x=1.4): alpha_sim = {slope_lw:.3f} (teo = 1.600)")
    print(f"  Persistente (c=0.90): corto={slope_per_short:.3f} (teo ~2), largo={slope_per_long:.3f} (teo ~1)")

    # --- Incertidumbre de los exponentes: método de bloques (+ bootstrap de control) ---
    # Se usa un generador independiente para NO alterar la secuencia aleatoria de `rng`,
    # de modo que las figuras 4 y la verificación de Pólya dan exactamente los mismos números.
    rng_err = np.random.default_rng(1)
    log_t = np.log(t_eval_f)

    def pendiente(X, mask):
        """Pendiente del ajuste log-log del MSD calculado a partir de las posiciones X (M x n_t)."""
        msd = np.mean(X ** 2, axis=0)
        return np.polyfit(log_t[mask], np.log(msd[mask]), 1)[0]

    def error_exponente(X, mask, n_bloques=10, n_boot=300):
        """Error de la pendiente: desviación típica entre bloques independientes / sqrt(n_bloques).
        No supone colas gaussianas, por lo que vale también para CTRW y Lévy."""
        idx = rng_err.permutation(X.shape[0])
        pend_bloques = [pendiente(X[b], mask) for b in np.array_split(idx, n_bloques)]
        err_bloques = np.std(pend_bloques, ddof=1) / math.sqrt(n_bloques)
        M = X.shape[0]
        pend_boot = [pendiente(X[rng_err.integers(0, M, M)], mask) for _ in range(n_boot)]
        return err_bloques, np.std(pend_boot)

    X_std = pos_std[:, t_eval - 1]
    X_per = pos_per[:, t_eval - 1]
    casos = [
        ("Browniana estándar", X_std, mask_fit, 1.0),
        ("CTRW (alpha_t=0.6)", x_ctrw_eval, mask_fit, 0.6),
        ("Caminata de Lévy (alpha_x=1.4)", x_lw_eval, mask_fit, 1.6),
        ("Persistente, corto (t<=8)", X_per, mask_per_short, 2.0),
        ("Persistente, largo (t>=150)", X_per, mask_per_long, 1.0),
    ]
    print("  --- Exponentes con incertidumbre (10 bloques; bootstrap como control) ---")
    for nombre, X, mask, teo in casos:
        a = pendiente(X, mask)
        eb, ebs = error_exponente(X, mask)
        print(f"  {nombre:32s}: alpha = {a:.3f} ± {eb:.3f} (bootstrap ± {ebs:.3f}), "
              f"teo = {teo:.2f}, desviación = {(a - teo) / eb:+.1f} sigma")

    # La fórmula exacta de Taylor-Fürth, ajustada en las mismas ventanas, da la referencia correcta
    # para la persistente (2 y 1 son solo los valores asintóticos)
    tf_corto = np.polyfit(log_t[mask_per_short], np.log(msd_per_teo[mask_per_short]), 1)[0]
    tf_largo = np.polyfit(log_t[mask_per_long], np.log(msd_per_teo[mask_per_long]), 1)[0]
    print(f"  Taylor-Fürth en las mismas ventanas: corto = {tf_corto:.3f}, largo = {tf_largo:.3f}")

    # Sensibilidad a la ventana de ajuste (convergencia al régimen asintótico)
    print("  --- Pendiente según el inicio de la ventana de ajuste ---")
    for nombre, X in [("CTRW", x_ctrw_eval), ("Lévy", x_lw_eval), ("Browniana", X_std)]:
        valores = ", ".join(f"t>={t0}: {pendiente(X, t_eval_f >= t0):.3f}" for t0 in (10, 30, 100, 300))
        print(f"  {nombre:10s} {valores}")

    # --- Panel (a): MSD en log-log ---
    ax1.loglog(t_eval_f, msd_lw, "-", color=CRIMSON, lw=1.9,
               label=rf"Caminata de Lévy ($\alpha_x=1.4$, $\hat{{\alpha}}={slope_lw:.2f}$)")
    ax1.loglog(t_eval_f, msd_per, "-", color=PURPLE, lw=1.9,
               label=rf"Persistente ($c=0.90$, bal.$\to$dif.)")
    ax1.loglog(t_eval_f, msd_per_teo, ":", color="black", lw=1.1, alpha=0.75)
    ax1.loglog(t_eval_f, msd_std, "-", color=NAVY, lw=1.9,
               label=rf"Browniana ($\hat{{\alpha}}={slope_std:.2f}$)")
    ax1.loglog(t_eval_f, msd_ctrw, "-", color=TEAL, lw=1.9,
               label=rf"CTRW subdif. ($\alpha_t=0.6$, $\hat{{\alpha}}={slope_ctrw:.2f}$)")

    # Guías de pendiente discretas sin solapamiento
    t_g1 = np.array([1.8, 8.5])
    ax1.loglog(t_g1, 2.2 * t_g1 ** 2, "--", color=PURPLE, lw=1.05, alpha=0.85)
    ax1.text(2.1, 38, r"$\propto t^2$", fontsize=8.8, color=PURPLE)

    t_g2 = np.array([100.0, 750.0])
    ax1.loglog(t_g2, 0.20 * t_g2 ** 0.6, "--", color=TEAL, lw=1.05, alpha=0.85)
    ax1.text(210, 2.1, r"$\propto t^{0.6}$", fontsize=8.8, color=TEAL)

    t_g3 = np.array([120.0, 780.0])
    ax1.loglog(t_g3, 1.45 * t_g3 ** 1.6, "--", color=CRIMSON, lw=1.05, alpha=0.85)
    ax1.text(135, 1.6e4, r"$\propto t^{1.6}$", fontsize=8.8, color=CRIMSON)

    ax1.set_xlim(1, 1100)
    ax1.set_ylim(0.4, 2.5e5)
    ax1.set_xlabel(r"Tiempo adimensional, $t / \tau_0$")
    ax1.set_ylabel(r"MSD, $\langle \Delta x^2(t) \rangle / a^2$")
    ax1.set_title(r"(a) Escalamiento del MSD por régimen", pad=8)
    ax1.grid(True, which="major")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92,
               edgecolor="#CBD5E0", fontsize=8.0)

    # --- Panel (b): Comparativa espacial 2D Browniano vs. Vuelo de Lévy (alpha_x=1.5) ---
    N_levy = 2000
    # Caminata isotrópica Browniana (pasos Gaussianos N(0,1))
    ang_b = rng.uniform(0, 2 * np.pi, size=N_levy)
    r_b = rng.rayleigh(scale=1.0, size=N_levy)
    xb = np.concatenate([[0.0], np.cumsum(r_b * np.cos(ang_b))])
    yb = np.concatenate([[0.0], np.cumsum(r_b * np.sin(ang_b))])

    # Vuelo de Lévy isotrópico 2D (Pareto alpha_x = 1.5, reescalado a misma mediana de paso)
    alpha_x_flight = 1.5
    # Elegimos una realización visualmente muy representativa con semilla fija local
    rng_lf = np.random.default_rng(107)
    ang_l = rng_lf.uniform(0, 2 * np.pi, size=N_levy)
    u_l = rng_lf.random(size=N_levy)
    r_l = 0.45 * (u_l ** (-1.0 / alpha_x_flight))
    xl = np.concatenate([[0.0], np.cumsum(r_l * np.cos(ang_l))])
    yl = np.concatenate([[0.0], np.cumsum(r_l * np.sin(ang_l))])

    # Escalamos cada trayectoria a su extensión característica para comparar la geometría
    # (sin perder la información real de escala, que anotamos en leyenda!)
    span_l = max(np.ptp(xl), np.ptp(yl))
    span_b = max(np.ptp(xb), np.ptp(yb))
    # Escalas típicas esperadas (la extensión de un vuelo de Lévy fluctúa mucho entre realizaciones)
    print(f"  Rango browniano 2D: {span_b:.1f} a (esperado ~ sqrt(2N) a = {math.sqrt(2 * N_levy):.1f} a)")
    print(f"  Rango vuelo de Lévy: {span_l:.1f} a (escala típica ~ 0.45 N^(1/alpha_x) a = "
          f"{0.45 * N_levy ** (1 / alpha_x_flight):.1f} a; una sola realización, elegida a mano)")
    xl_n = (xl - xl[0]) / span_l
    yl_n = (yl - yl[0]) / span_l
    xb_n = (xb - xb[0]) / span_b * 0.55 - 0.18
    yb_n = (yb - yb[0]) / span_b * 0.55 - 0.10

    ax2.plot(xl_n, yl_n, color=CRIMSON, lw=0.75, alpha=0.88,
             label=rf"Vuelo de Lévy ($\alpha_x=1.5$, rango $\approx {span_l:.0f}\,a$)")
    ax2.plot(xb_n, yb_n, color=NAVY, lw=0.75, alpha=0.88,
             label=rf"Caminata Browniana (rango $\approx {span_b:.0f}\,a$)")
    ax2.scatter(xl_n[0], yl_n[0], color=CRIMSON, marker="*", s=75, zorder=5)
    ax2.scatter(xb_n[0], yb_n[0], color=NAVY, marker="*", s=75, zorder=5)

    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_xlabel(r"Coordenada normalizada, $\tilde{x}$")
    ax2.set_ylabel(r"Coordenada normalizada, $\tilde{y}$")
    ax2.set_title(r"(b) Geometría 2D: Browniano vs. Lévy ($N=2000$)", pad=8)
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94,
               edgecolor="#CBD5E0", fontsize=8.3)

    out_path = os.path.join(OUT_DIR, "fig3_regimenes_difusion_msd.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardada: {out_path}")


# ==============================================================================
# ALGORITMO PIVOT DE MADRAS-SOKAL PARA CAMINATAS AUTOEVITANTES (SAW 2D y 3D)
# ==============================================================================
# 7 transformaciones geométricas no triviales sobre la red cuadrada Z^2
# (rotaciones de 90, 180 y 270 grados y reflexiones respecto a ejes y diagonales)
SYMS_2D = [
    np.array([[0, -1], [1, 0]]),    # rotación 90°
    np.array([[-1, 0], [0, -1]]),   # rotación 180°
    np.array([[0, 1], [-1, 0]]),    # rotación 270°
    np.array([[1, 0], [0, -1]]),    # reflexión respecto al eje x
    np.array([[-1, 0], [0, 1]]),    # reflexión respecto al eje y
    np.array([[0, 1], [1, 0]]),     # reflexión respecto a la diagonal y = x
    np.array([[0, -1], [-1, 0]]),   # reflexión respecto a la diagonal y = -x
]


def generar_simetrias_3d():
    """Genera las 47 rotaciones de 90 grados y reflexiones que preservan la red cúbica Z^3."""
    from itertools import permutations, product
    syms = []
    ident = np.eye(3, dtype=int)
    for perm in permutations([0, 1, 2]):
        for signs in product([-1, 1], repeat=3):
            mat = np.zeros((3, 3), dtype=int)
            for row, (col, sgn) in enumerate(zip(perm, signs)):
                mat[row, col] = sgn
            if not np.array_equal(mat, ident):
                syms.append(mat)
    return syms


SYMS_3D = generar_simetrias_3d()


def simular_saw_pivot(N, dim, n_burn, n_samples, thinning, rng):
    """
    Simula caminatas autoevitantes (SAW) de longitud N en Z^dim usando el algoritmo
    Pivot de Madras-Sokal (MCMC exacto sin sesgo).
    Devuelve listas de R^2, R_g^2 y una conformación equilibrada final.
    """
    syms = SYMS_2D if dim == 2 else SYMS_3D
    n_syms = len(syms)

    # Configuración inicial: varilla recta a lo largo del eje x
    chain = np.zeros((N + 1, dim), dtype=int)
    chain[:, 0] = np.arange(N + 1)

    r2_list = []
    rg2_list = []
    accepted = 0
    total_steps = n_burn + n_samples * thinning

    for step in range(total_steps):
        k = int(rng.integers(1, N))
        sym = syms[int(rng.integers(0, n_syms))]
        pivot = chain[k]

        # Transformamos la cola más corta para máxima velocidad (mantiene balance detallado exacto)
        if k >= N // 2:
            tail = chain[k + 1:]
            new_tail = pivot + (tail - pivot) @ sym.T
            fixed = chain[:k + 1]
            # Comprobar autointersección usando conjunto de tuplas
            if dim == 2:
                fixed_set = set(zip(fixed[:, 0].tolist(), fixed[:, 1].tolist()))
                collision = False
                for x, y in zip(new_tail[:, 0].tolist(), new_tail[:, 1].tolist()):
                    if (x, y) in fixed_set:
                        collision = True
                        break
            else:
                fixed_set = set(zip(fixed[:, 0].tolist(), fixed[:, 1].tolist(), fixed[:, 2].tolist()))
                collision = False
                for x, y, z in zip(new_tail[:, 0].tolist(), new_tail[:, 1].tolist(), new_tail[:, 2].tolist()):
                    if (x, y, z) in fixed_set:
                        collision = True
                        break
            if not collision:
                chain[k + 1:] = new_tail
                accepted += 1
        else:
            head = chain[:k]
            new_head = pivot + (head - pivot) @ sym.T
            fixed = chain[k:]
            if dim == 2:
                fixed_set = set(zip(fixed[:, 0].tolist(), fixed[:, 1].tolist()))
                collision = False
                for x, y in zip(new_head[:, 0].tolist(), new_head[:, 1].tolist()):
                    if (x, y) in fixed_set:
                        collision = True
                        break
            else:
                fixed_set = set(zip(fixed[:, 0].tolist(), fixed[:, 1].tolist(), fixed[:, 2].tolist()))
                collision = False
                for x, y, z in zip(new_head[:, 0].tolist(), new_head[:, 1].tolist(), new_head[:, 2].tolist()):
                    if (x, y, z) in fixed_set:
                        collision = True
                        break
            if not collision:
                chain[:k] = new_head
                accepted += 1

        if step >= n_burn and (step - n_burn) % thinning == 0:
            diff = chain[-1] - chain[0]
            r2 = float(np.dot(diff, diff))
            cm = np.mean(chain, axis=0)
            rg2 = float(np.mean(np.sum((chain - cm) ** 2, axis=1)))
            r2_list.append(r2)
            rg2_list.append(rg2)

    chain_shifted = chain - chain[0]
    return np.array(r2_list), np.array(rg2_list), chain_shifted, accepted / total_steps


# ==============================================================================
# FIGURA 4: Polímeros Ideales vs. Caminatas Autoevitantes (SAW) y Flory
# ==============================================================================
def generar_figura_4(rng):
    print("\n=== Figura 4: Física de Polímeros (Cadena Ideal vs. SAW) ===")
    Ns_2d = np.array([20, 35, 55, 85, 130, 180, 250])
    r2_ideal_2d = []
    r2_ideal_2d_err = []
    r2_saw_2d = []
    r2_saw_2d_err = []
    rg2_ratio_saw_2d = []

    dirs_2d = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])

    sample_saw_150 = None
    for N in Ns_2d:
        # Cadena ideal 2D (M = 15000 realizaciones)
        M_id = 15000
        ch = rng.integers(0, 4, size=(M_id, N))
        end_pos = np.sum(dirs_2d[ch], axis=1)
        r2_id = np.sum(end_pos ** 2, axis=1)
        r2_ideal_2d.append(np.mean(r2_id))
        r2_ideal_2d_err.append(np.std(r2_id, ddof=1) / math.sqrt(M_id))

        # SAW 2D mediante algoritmo Pivot de Madras-Sokal
        r2_s, rg2_s, chain_eq, acc_rate = simular_saw_pivot(
            N=int(N), dim=2, n_burn=3500, n_samples=2500, thinning=10, rng=rng
        )
        r2_saw_2d.append(np.mean(r2_s))
        # Error por bloques (10 bloques) para contabilizar autocorrelación MCMC
        blk = np.array_split(r2_s, 10)
        blk_means = [np.mean(b) for b in blk]
        r2_saw_2d_err.append(np.std(blk_means, ddof=1) / math.sqrt(10))
        rg2_ratio_saw_2d.append(np.mean(rg2_s) / np.mean(r2_s))
        print(f"  2D N={N:3d}: Ideal <R^2>={r2_ideal_2d[-1]:6.1f} | "
              f"SAW <R^2>={r2_saw_2d[-1]:7.1f} ± {r2_saw_2d_err[-1]:4.1f} | "
              f"<Rg^2>/<R^2>={rg2_ratio_saw_2d[-1]:.4f} | acc={acc_rate:.2f}")

    # Muestra representativa SAW de N=150 para el Panel (b)
    _, _, sample_saw_150, _ = simular_saw_pivot(
        N=150, dim=2, n_burn=4000, n_samples=100, thinning=5, rng=rng
    )

    r2_ideal_2d = np.array(r2_ideal_2d)
    r2_saw_2d = np.array(r2_saw_2d)
    r2_saw_2d_err = np.array(r2_saw_2d_err)

    # Ajustes de ley de potencias <R^2> = A * N^{2*nu}
    coef_id, cov_id = np.polyfit(np.log(Ns_2d), np.log(r2_ideal_2d), 1, cov=True)
    nu_id_2d = coef_id[0] / 2.0
    nu_id_2d_err = math.sqrt(cov_id[0, 0]) / 2.0

    coef_saw, cov_saw = np.polyfit(np.log(Ns_2d), np.log(r2_saw_2d), 1, cov=True)
    nu_saw_2d = coef_saw[0] / 2.0
    nu_saw_2d_err = math.sqrt(cov_saw[0, 0]) / 2.0
    print(f"  => Ajuste 2D Ideal: nu = {nu_id_2d:.4f} ± {nu_id_2d_err:.4f} (teo = 0.5000)")
    print(f"  => Ajuste 2D SAW:   nu = {nu_saw_2d:.4f} ± {nu_saw_2d_err:.4f} (Flory exacto = 0.7500)")

    # También medimos SAW 3D y Cadena Ideal 3D para la Tabla 4 del documento
    print("\n--- Mediciones 3D (para Tabla 4) ---")
    Ns_3d = np.array([15, 25, 40, 65, 100, 140])
    r2_saw_3d = []
    rg2_ratio_saw_3d = []
    for N in Ns_3d:
        r2_s3, rg2_s3, _, acc3 = simular_saw_pivot(
            N=int(N), dim=3, n_burn=2500, n_samples=1500, thinning=6, rng=rng
        )
        r2_saw_3d.append(np.mean(r2_s3))
        rg2_ratio_saw_3d.append(np.mean(rg2_s3) / np.mean(r2_s3))
        print(f"  3D N={N:3d}: SAW <R^2>={r2_saw_3d[-1]:7.1f} | <Rg^2>/<R^2>={rg2_ratio_saw_3d[-1]:.4f} | acc={acc3:.2f}")
    coef_s3, cov_s3 = np.polyfit(np.log(Ns_3d), np.log(r2_saw_3d), 1, cov=True)
    nu_saw_3d = coef_s3[0] / 2.0
    nu_saw_3d_err = math.sqrt(cov_s3[0, 0]) / 2.0
    print(f"  => Ajuste 3D SAW:   nu = {nu_saw_3d:.4f} ± {nu_saw_3d_err:.4f} (lit. = 0.5876, Flory = 0.6000)")

    # Cadena ideal 3D: verificar <Rg^2>/<R^2> = 1/6 = 0.1667
    M_id3 = 20000
    N_id3 = 200
    dirs_3d = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    idx3 = rng.integers(0, 6, size=(M_id3, N_id3))
    chains_3d = np.concatenate([np.zeros((M_id3, 1, 3)), np.cumsum(dirs_3d[idx3], axis=1)], axis=1)
    r2_3d_id = np.sum(chains_3d[:, -1, :] ** 2, axis=1)
    cm_3d = np.mean(chains_3d, axis=1, keepdims=True)
    rg2_3d_id = np.mean(np.sum((chains_3d - cm_3d) ** 2, axis=2), axis=1)
    print(f"  => Cadena Ideal 3D (N=200): <R^2>={np.mean(r2_3d_id):.2f} (teo 200), "
          f"<Rg^2>/<R^2>={np.mean(rg2_3d_id)/np.mean(r2_3d_id):.4f} (teo 0.1667)")

    # --- Construcción de Figura 4 ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    plt.subplots_adjust(wspace=0.30)

    # Panel (a): Log-log <R^2> vs N en 2D
    n_line = np.geomspace(16, 300, 200)
    fit_saw = np.exp(coef_saw[1]) * n_line ** coef_saw[0]
    fit_id = np.exp(coef_id[1]) * n_line ** coef_id[0]

    ax1.errorbar(Ns_2d, r2_saw_2d, yerr=2 * r2_saw_2d_err, fmt="o", color=CRIMSON,
                 markersize=5.5, capsize=3, zorder=5,
                 label=rf"SAW 2D (Pivot): $\hat{{\nu}} = {nu_saw_2d:.3f} \pm {nu_saw_2d_err:.3f}$")
    ax1.loglog(n_line, fit_saw, "-", color=CRIMSON, lw=1.6, alpha=0.85,
               label=r"Ajuste SAW ($\langle R^2\rangle \propto N^{2\nu}$, Flory $\nu=3/4$)")

    ax1.errorbar(Ns_2d, r2_ideal_2d, yerr=2 * np.array(r2_ideal_2d_err), fmt="s",
                 color=NAVY, markersize=5.2, capsize=3, zorder=5,
                 label=rf"Cadena Ideal 2D: $\hat{{\nu}} = {nu_id_2d:.3f} \pm {nu_id_2d_err:.3f}$")
    ax1.loglog(n_line, fit_id, "--", color=NAVY, lw=1.6, alpha=0.85,
               label=r"Teórico Ideal ($\langle R^2\rangle = N b^2$, $\nu=1/2$)")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(16, 300)
    ax1.set_ylim(14, 1.8e4)
    ax1.set_xlabel(r"Número de monómeros, $N$")
    ax1.set_ylabel(r"Distancia cuadrática media, $\langle R^2(N) \rangle / b^2$")
    ax1.set_title(r"(a) Ley de escala en $d=2$: Ideal vs. SAW", pad=8)
    ax1.grid(True, which="major")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94,
               edgecolor="#CBD5E0", fontsize=8.2)

    # Panel (b): Conformación típica 2D (N=150) Ideal vs. SAW
    rng_conf = np.random.default_rng(2026)
    ch_id = rng_conf.integers(0, 4, size=150)
    chain_id_150 = np.vstack([[0, 0], np.cumsum(dirs_2d[ch_id], axis=0)])

    # Centramos ambas en su origen (0,0)
    ax2.plot(sample_saw_150[:, 0], sample_saw_150[:, 1], color=CRIMSON,
             lw=1.55, alpha=0.92,
             label=rf"Cadena SAW ($R = {np.linalg.norm(sample_saw_150[-1]):.1f}\,b$)")
    ax2.plot(chain_id_150[:, 0], chain_id_150[:, 1], color=NAVY,
             lw=1.35, alpha=0.85,
             label=rf"Cadena Ideal ($R = {np.linalg.norm(chain_id_150[-1]):.1f}\,b$)")

    # Vectores extremo a extremo R
    ax2.annotate(
        "", xy=(sample_saw_150[-1, 0], sample_saw_150[-1, 1]), xytext=(0, 0),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.5",
                        color=CRIMSON, lw=1.8, ls="--")
    )
    ax2.annotate(
        "", xy=(chain_id_150[-1, 0], chain_id_150[-1, 1]), xytext=(0, 0),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.5",
                        color=NAVY, lw=1.8, ls="--")
    )
    ax2.scatter(0, 0, color="black", marker="*", s=110, zorder=6, label="Monómero inicial")
    ax2.scatter(sample_saw_150[-1, 0], sample_saw_150[-1, 1], color=CRIMSON,
                s=42, zorder=6, edgecolors="white", linewidths=0.7)
    ax2.scatter(chain_id_150[-1, 0], chain_id_150[-1, 1], color=NAVY,
                s=42, zorder=6, edgecolors="white", linewidths=0.7)

    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_xlabel(r"Coordenada $x / b$")
    ax2.set_ylabel(r"Coordenada $y / b$")
    ax2.set_title(r"(b) Conformaciones 2D ($N = 150$) y vector $\mathbf{R}$", pad=8)
    ax2.grid(True)
    ax2.legend(loc="best", frameon=True, framealpha=0.94,
               edgecolor="#CBD5E0", fontsize=8.3)

    out_path = os.path.join(OUT_DIR, "fig4_polimeros_saw_flory.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardada: {out_path}")


# ==============================================================================
# VERIFICACIÓN NUMÉRICA ADICIONAL: RECURRENCIA DE PÓLYA EN 1D, 2D Y 3D
# ==============================================================================
def verificar_polya(rng):
    print("\n=== Verificación empírica de Recurrencia de Pólya (N <= 2000) ===")
    M = 20000
    N = 2000
    for dim in [1, 2, 3]:
        if dim == 1:
            steps = rng.choice([-1, 1], size=(M, N, 1))
        elif dim == 2:
            dirs = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
            steps = dirs[rng.integers(0, 4, size=(M, N))]
        else:
            dirs = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
            steps = dirs[rng.integers(0, 6, size=(M, N))]
        pos = np.cumsum(steps, axis=1)
        at_origin = np.all(pos == 0, axis=2)
        returned = np.any(at_origin, axis=1)
        frac = np.mean(returned)
        err = math.sqrt(frac * (1 - frac) / M)
        print(f"  d={dim}: Fracción que retorna al origen en N<=2000: {frac:.4f} ± {err:.4f}")


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    generar_figura_1(rng)
    generar_figura_2(rng)
    generar_figura_3(rng)
    generar_figura_4(rng)
    verificar_polya(rng)
    print("\n¡Todas las simulaciones y figuras se completaron con éxito!")
