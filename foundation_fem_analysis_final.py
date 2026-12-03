import streamlit as st
import numpy as np
import openseespy.opensees as ops
import matplotlib.pyplot as plt
import pandas as pd
import math
import io
from scipy.interpolate import griddata

st.set_page_config(page_title="Foundation FEM Analysis", layout="wide")

LAYER_NAMES = ["Loose sand (0–3 m)", "Medium sand (3–24 m)", "Dense sand (24–39 m)", "Very dense sand (39–45 m)"]
DEFAULT_E = [11937.0, 7384.8, 8519.1, 9149.4]
DEFAULT_PHI = [29.72, 31.35, 32.63, 33.33]
DEFAULT_C = [0.0, 0.0, 0.0, 0.0]
DEFAULT_PSI = [0.0, 1.347624556, 2.626422826, 3.327369467]
DILATION_VALUES = DEFAULT_PSI[:]
DEFAULT_K0 = [0.50, 0.479858986, 0.460931238, 0.450669679]
K0_VALUES = DEFAULT_K0[:]
NU = [0.30, 0.30, 0.35, 0.35]
GAMMA_BULK = [16.0, 18.5, 19.5, 21.5]
GAMMA_SAT = [16.0, 18.5, 19.5, 21.5]
LAYER_BOUNDS = [0.0, 3.0, 24.0, 39.0, 45.0]
GAMMA_W = 9.81


def layer_index(depth):
    if depth <= 3.0:
        return 0
    if depth <= 24.0:
        return 1
    if depth <= 39.0:
        return 2
    return 3


def sigma_v_effective(depth, water_table):
    if depth <= 0:
        return 0.0
    cuts = [0.0, depth]
    cuts += [b for b in LAYER_BOUNDS[1:-1] if 0 < b < depth]
    if 0 < water_table < depth:
        cuts.append(float(water_table))
    cuts = sorted(set(cuts))
    sigma = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b)
        li = layer_index(mid)
        gamma = GAMMA_BULK[li] if mid <= water_table else max(GAMMA_SAT[li] - GAMMA_W, 0.1)
        sigma += gamma * (b - a)
    return sigma


IS6403_TABLE = np.array([
    [0.0, 5.14, 1.00, 0.00], [5.0, 6.49, 1.57, 0.45],
    [10.0, 8.35, 2.47, 1.22], [15.0, 10.98, 3.94, 2.65],
    [20.0, 14.83, 6.40, 5.39], [25.0, 20.72, 10.66, 10.88],
    [30.0, 30.14, 18.40, 22.40], [35.0, 46.12, 33.30, 48.03],
    [40.0, 75.31, 64.20, 109.41], [45.0, 138.88, 134.88, 271.76],
    [50.0, 266.89, 319.07, 762.89],
], dtype=float)


def bearing_factors_is6403(phi_deg):
    phi = float(phi_deg)
    if not 0.0 <= phi <= 50.0:
        raise ValueError("IS 6403 Table 1 interpolation is supported for phi from 0 to 50 degrees.")
    nc = float(np.interp(phi, IS6403_TABLE[:, 0], IS6403_TABLE[:, 1]))
    nq = float(np.interp(phi, IS6403_TABLE[:, 0], IS6403_TABLE[:, 2]))
    ng = float(np.interp(phi, IS6403_TABLE[:, 0], IS6403_TABLE[:, 3]))
    return nc, nq, ng


def water_table_factor_is6403(Df, B, WT):
    if WT <= Df:
        return 0.5
    if WT >= Df + B:
        return 1.0
    return 0.5 + 0.5 * (WT - Df) / B


def terzaghi_square_bearing(P, B, Df, WT, phi_deg, cohesion, fos, failure_mode="General shear"):
    B = float(B); Df = float(Df); WT = float(WT)
    P = float(P); c = max(float(cohesion), 0.0); fos = max(float(fos), 1.0)
    phi_input = float(phi_deg)
    if failure_mode.lower().startswith("local"):
        phi_used = math.degrees(math.atan(0.67 * math.tan(math.radians(phi_input))))
        cohesion_multiplier = 2.0 / 3.0
    else:
        phi_used = phi_input
        cohesion_multiplier = 1.0
    Nc, Nq, Ngamma = bearing_factors_is6403(phi_used)
    q0 = sigma_v_effective(Df, WT)
    sigma_total_over_B = 0.0
    cuts = [Df, Df + B]
    cuts += [z for z in LAYER_BOUNDS[1:-1] if Df < z < Df + B]
    cuts += [WT] if Df < WT < Df + B else []
    cuts = sorted(set(cuts))
    for a, b in zip(cuts[:-1], cuts[1:]):
        mid = 0.5 * (a + b)
        li = layer_index(mid)
        gamma = GAMMA_BULK[li] if mid <= WT else GAMMA_SAT[li]
        sigma_total_over_B += gamma * (b - a)
    gamma_avg = max(sigma_total_over_B / B, 0.1)
    sc, sq, sg = 1.3, 1.2, 0.8
    dc = 1.0 + 0.2 * (Df / B) * math.sqrt(max(Nq, 0.0))
    if phi_used > 10.0:
        dq = dg = 1.0 + 0.1 * (Df / B) * math.sqrt(max(Nq, 0.0))
    else:
        dq = dg = 1.0
    Wprime = water_table_factor_is6403(Df, B, WT)
    q_cohesion = cohesion_multiplier * c * Nc * sc * dc
    q_surcharge = q0 * (Nq - 1.0) * sq * dq
    q_gamma = 0.5 * B * gamma_avg * Ngamma * sg * dg * Wprime
    q_ult_net = max(q_cohesion + q_surcharge + q_gamma, 0.0)
    q_safe_net = q_ult_net / fos
    q_safe_gross = q_safe_net + q0
    q_applied_gross = P / (B * B)
    q_applied_net = q_applied_gross - q0
    allowable_gross_load = q_safe_gross * B * B
    actual_fs = q_ult_net / q_applied_net if q_applied_net > 0 else float("inf")
    return {
        "phi_base": phi_input, "phi_used": phi_used, "c_base": c,
        "Nq": Nq, "Nc": Nc, "Ngamma": Ngamma,
        "q_surcharge": q0, "gamma_avg": gamma_avg, "Wprime": Wprime,
        "sc": sc, "sq": sq, "sgamma": sg, "dc": dc, "dq": dq, "dgamma": dg,
        "q_cohesion_term": q_cohesion, "q_surcharge_term": q_surcharge,
        "q_gamma_term": q_gamma, "q_ult_gross": q_ult_net + q0,
        "q_ult_net": q_ult_net, "q_safe_net": q_safe_net,
        "q_safe_gross": q_safe_gross, "q_applied_gross": q_applied_gross,
        "q_applied_net": q_applied_net, "allowable_load": allowable_gross_load,
        "actual_fs": actual_fs, "fos": fos,
        "bearing_ok": q_applied_net <= q_safe_net,
        "failure_mode": failure_mode,
    }



def run_pile_tz_fem(P, Dpile, Lpile, Ep, gamma_pile, pile_type,
                    WT, E_values, phi_values, c_values, fos,
                    gamma_bulk_values=None, gamma_sat_values=None,
                    progress_callback=None):
    """Axial 1D finite-element pile model with nonlinear t-z and Q-z springs.

    The pile is a solid square section B x B. The pile is discretized into
    axial bar elements. Nonlinear shaft springs are attached at segment
    midpoints and a nonlinear toe spring is applied at the pile tip.
    Loads are total head loads in kN (not plane-strain line loads).
    """
    P = float(P); B = float(Dpile); L = float(Lpile); Ep = float(Ep)
    WT = float(WT); gamma_pile = float(gamma_pile); fos = max(float(fos), 1.0)
    phi_values = np.asarray(phi_values, dtype=float)
    c_values = np.asarray(c_values, dtype=float)
    gamma_bulk_values = np.asarray(GAMMA_BULK if gamma_bulk_values is None else gamma_bulk_values, dtype=float)
    gamma_sat_values = np.asarray(GAMMA_SAT if gamma_sat_values is None else gamma_sat_values, dtype=float)

    if P <= 0 or B <= 0 or Ep <= 0:
        raise ValueError("Head load, pile width and pile Young's modulus must be positive.")
    if B > 2.0:
        raise ValueError("Pile width B is limited to 2.0 m in this application.")
    if L < 2.0 or L > 30.0:
        raise ValueError("Pile length L must be between 2 m and 30 m.")
    if WT < 0.0 or WT > 45.0:
        raise ValueError("Groundwater-table depth must be between 0 and 45 m.")
    for name, arr in (("phi", phi_values), ("cohesion", c_values),
                      ("bulk unit weight", gamma_bulk_values),
                      ("saturated unit weight", gamma_sat_values)):
        if arr.size != 4:
            raise ValueError(f"Exactly four values are required for {name}.")
    if np.any(phi_values < 0) or np.any(phi_values > 50):
        raise ValueError("Soil friction angles must be between 0 and 50 degrees.")

    # Square pile: A = B² and actual perimeter = 4B. API curves use the
    # equivalent circular diameter having the same cross-sectional area.
    area = B * B
    perimeter = 4.0 * B
    d_eq = math.sqrt(4.0 * area / math.pi)

    # Segment boundaries include soil boundaries and the groundwater table.
    base_depths = np.arange(0.0, L + 0.250001, 0.5)
    key_depths = [0.0, L, 3.0, 24.0, 39.0, WT]
    z = np.unique(np.round(np.clip(np.r_[base_depths, key_depths], 0.0, L), 8))
    if z[0] > 0.0:
        z = np.r_[0.0, z]
    if z[-1] < L:
        z = np.r_[z, L]
    dz = np.diff(z)
    z_mid = 0.5 * (z[:-1] + z[1:])
    n_seg = len(dz)
    n_node = n_seg + 1

    def local_sigma_v_eff(depth):
        depth = float(depth)
        if depth <= 0.0:
            return 0.0
        cuts = [0.0, depth]
        cuts += [bnd for bnd in LAYER_BOUNDS[1:-1] if 0.0 < bnd < depth]
        if 0.0 < WT < depth:
            cuts.append(WT)
        cuts = sorted(set(cuts))
        total = 0.0
        for za, zb in zip(cuts[:-1], cuts[1:]):
            mid = 0.5 * (za + zb)
            li = layer_index(mid)
            gamma_eff = (float(gamma_bulk_values[li]) if mid <= WT else
                         max(float(gamma_sat_values[li]) - GAMMA_W, 0.1))
            total += gamma_eff * (zb - za)
        return total

    segment_layers = np.asarray([layer_index(d) for d in z_mid], dtype=int)
    phi_seg = phi_values[segment_layers]
    c_seg = c_values[segment_layers]
    sigma_eff_seg = np.asarray([local_sigma_v_eff(d) for d in z_mid], dtype=float)

    # Ultimate unit shaft resistance: beta-method form. The bored-pile K and
    # delta assumptions are explicitly exposed in the result report.
    if str(pile_type).lower().startswith("bored"):
        K_seg = np.maximum(1.0 - np.sin(np.radians(phi_seg)), 0.0)
        delta_seg = phi_seg.copy()
        interface_rule = "Bored: K = 1 − sin(phi), delta = phi"
    else:
        K_seg = np.ones_like(phi_seg)
        delta_seg = np.maximum(phi_seg - 5.0, 0.0)
        interface_rule = "Driven: K = 1.0, delta = phi − 5 degrees"
    tau_ult = np.maximum(c_seg + K_seg * sigma_eff_seg *
                         np.tan(np.radians(delta_seg)), 0.0)
    shaft_capacity_segments = tau_ult * perimeter * dz
    Qs = float(np.sum(shaft_capacity_segments))

    # Toe capacity using the same classical Nq formulation used in the prior
    # pile app. It is a preliminary estimate, not a substitute for a pile-code
    # method or a static load test.
    toe_layer = layer_index(min(L, 44.999999))
    phi_toe_rad = math.radians(float(phi_values[toe_layer]))
    if abs(phi_toe_rad) < 1.0e-10:
        Nq = 1.0
        Nc = 5.14
    else:
        Nq = math.exp(math.pi * math.tan(phi_toe_rad)) * (
            math.tan(math.pi / 4.0 + phi_toe_rad / 2.0) ** 2)
        Nc = (Nq - 1.0) / max(math.tan(phi_toe_rad), 1.0e-10)
    sigma_tip = local_sigma_v_eff(L)
    q_toe_ult = max(float(c_values[toe_layer]), 0.0) * Nc + sigma_tip * Nq
    Qb = max(q_toe_ult * area, 0.0)
    Qu = Qs + Qb

    # Effective pile self-weight is included as distributed axial body load.
    pile_weight_segments = np.asarray([
        (gamma_pile if d <= WT else max(gamma_pile - GAMMA_W, 0.0)) * area * h
        for d, h in zip(z_mid, dz)
    ], dtype=float)
    Wp = float(np.sum(pile_weight_segments))
    allowable_head_load = max(Qu / fos - Wp, 0.0)
    capacity_ok = P <= allowable_head_load

    # API RP2GEO sand t-z shape (z/z_peak, t/t_ult); use 1% equivalent
    # diameter as the default peak-mobilisation displacement.
    z_peak = 0.01 * d_eq
    tz_x = np.asarray([0.0, 0.16, 0.31, 0.57, 0.80, 1.0, 2.0]) * z_peak
    tz_y = np.asarray([0.0, 0.30, 0.50, 0.75, 0.90, 1.0, 1.0])
    # API Q-z curve for sand: q/q_ult against z/D.
    qz_x = np.asarray([0.0, 0.002, 0.013, 0.042, 0.073, 0.10, 0.20]) * d_eq
    qz_y = np.asarray([0.0, 0.25, 0.50, 0.75, 0.90, 1.0, 1.0])

    def curve_value_slope(value, x_points, y_points):
        value = max(float(value), 0.0)
        if value >= x_points[-1]:
            return float(y_points[-1]), 0.0
        idx = max(0, min(int(np.searchsorted(x_points, value, side="right") - 1),
                         len(x_points) - 2))
        slope = (y_points[idx + 1] - y_points[idx]) / (x_points[idx + 1] - x_points[idx])
        return float(y_points[idx] + slope * (value - x_points[idx])), float(slope)

    # Linear axial bar stiffness matrix for the pile.
    K_bar = np.zeros((n_node, n_node), dtype=float)
    for i, h in enumerate(dz):
        k_axial = Ep * area / float(h)
        K_bar[i, i] += k_axial
        K_bar[i + 1, i + 1] += k_axial
        K_bar[i, i + 1] -= k_axial
        K_bar[i + 1, i] -= k_axial

    # Consistent nodal loads for pile self-weight.
    weight_load = np.zeros(n_node, dtype=float)
    for i, weight in enumerate(pile_weight_segments):
        weight_load[i] += 0.5 * weight
        weight_load[i + 1] += 0.5 * weight

    def assemble(w, head_load, details=False):
        residual = K_bar @ w
        tangent = K_bar.copy()
        shaft_force = np.zeros(n_seg, dtype=float)
        mobilization = np.zeros(n_seg, dtype=float)
        for i in range(n_seg):
            w_mid = 0.5 * (w[i] + w[i + 1])
            frac, slope = curve_value_slope(w_mid, tz_x, tz_y)
            mobilization[i] = frac
            shaft_force[i] = shaft_capacity_segments[i] * frac
            residual[i] += 0.5 * shaft_force[i]
            residual[i + 1] += 0.5 * shaft_force[i]
            k_spring = 0.25 * shaft_capacity_segments[i] * slope
            tangent[i, i] += k_spring
            tangent[i, i + 1] += k_spring
            tangent[i + 1, i] += k_spring
            tangent[i + 1, i + 1] += k_spring

        toe_frac, toe_slope = curve_value_slope(w[-1], qz_x, qz_y)
        toe_force = Qb * toe_frac
        residual[-1] += toe_force
        tangent[-1, -1] += Qb * toe_slope

        external = weight_load.copy()
        external[0] += float(head_load)
        residual -= external
        if details:
            return residual, tangent, shaft_force, mobilization, toe_force
        return residual, tangent

    def solve_head_load(head_load, initial_w):
        w = np.asarray(initial_w, dtype=float).copy()
        load_scale = max(float(head_load) + Wp, 1.0)
        for iteration in range(60):
            residual, tangent = assemble(w, head_load)
            norm_before = float(np.linalg.norm(residual))
            if norm_before <= 1.0e-8 * load_scale:
                return w, iteration + 1, norm_before
            try:
                increment = np.linalg.solve(tangent, -residual)
            except np.linalg.LinAlgError as exc:
                raise RuntimeError("Pile load-transfer stiffness became singular. The applied load may exceed the available shaft-plus-toe resistance.") from exc

            alpha = 1.0
            accepted = False
            while alpha >= 1.0 / 1024.0:
                trial = w + alpha * increment
                if np.min(trial) < -1.0e-9:
                    alpha *= 0.5
                    continue
                trial = np.maximum(trial, 0.0)
                trial_norm = float(np.linalg.norm(assemble(trial, head_load)[0]))
                if trial_norm < norm_before * (1.0 - 1.0e-4 * alpha) or trial_norm <= 1.0e-8 * load_scale:
                    w = trial
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                if norm_before <= 1.0e-6 * load_scale:
                    return w, iteration + 1, norm_before
                raise RuntimeError(
                    f"Pile load-transfer iteration did not converge at head load {head_load:.1f} kN. "
                    f"Residual = {norm_before:.3g} kN. Check whether the load exceeds the model resistance."
                )
        final_norm = float(np.linalg.norm(assemble(w, head_load)[0]))
        if final_norm > 1.0e-6 * load_scale:
            raise RuntimeError(f"Pile load-transfer model did not converge (residual {final_norm:.3g} kN).")
        return w, 60, final_norm

    load_cases = [0.0] + list(np.linspace(P / 10.0, P, 10))
    w_current = np.zeros(n_node, dtype=float)
    load_rows = []
    depth_profiles = {"Depth below pile head (m)": z.copy()}
    final_w = None
    final_shaft_force = None
    final_mobilization = None
    final_toe_force = 0.0
    final_iterations = 0

    for step_i, head_load in enumerate(load_cases):
        w_current, iterations, residual_norm = solve_head_load(float(head_load), w_current)
        res, tangent, shaft_force, mobilization, toe_force = assemble(
            w_current, float(head_load), details=True)
        total_soil_shaft = float(np.sum(shaft_force))
        head_settlement = float(w_current[0] * 1000.0)
        toe_settlement = float(w_current[-1] * 1000.0)
        load_rows.append({
            "Applied head load (kN)": float(head_load),
            "Effective pile self-weight (kN)": Wp,
            "Total head load + pile weight (kN)": float(head_load) + Wp,
            "Pile-head settlement (mm)": head_settlement,
            "Pile-toe settlement (mm)": toe_settlement,
            "Mobilized shaft resistance (kN)": total_soil_shaft,
            "Mobilized toe resistance (kN)": float(toe_force),
            "Newton iterations": int(iterations),
        })
        depth_profiles[f"P={head_load:.0f} kN | Pile movement (mm)"] = w_current * 1000.0
        final_w = w_current.copy()
        final_shaft_force = shaft_force.copy()
        final_mobilization = mobilization.copy()
        final_toe_force = float(toe_force)
        final_iterations = int(iterations)
        if progress_callback:
            fraction = (step_i + 1) / len(load_cases)
            progress_callback(fraction, f"Solving axial pile load-transfer step {step_i + 1}/{len(load_cases)}")

    # The internal axial force is recovered from each pile bar element.
    axial_force = Ep * area * (final_w[:-1] - final_w[1:]) / dz
    axial_stress = axial_force / area
    pile_disp_mid = 0.5 * (final_w[:-1] + final_w[1:]) * 1000.0
    tau_mobilized = tau_ult * final_mobilization

    stress_table = pd.DataFrame({
        "Depth (m)": z_mid,
        "Axial force in pile (kN)": axial_force,
        "Axial stress in pile (kPa)": axial_stress,
        "Pile movement at segment midpoint (mm)": pile_disp_mid,
        "Ultimate shaft friction (kPa)": tau_ult,
        "Mobilized shaft friction (kPa)": tau_mobilized,
        "t/t_ult": final_mobilization,
    })
    load_settlement_table = pd.DataFrame(load_rows)
    movement_values = load_settlement_table["Pile-head settlement (mm)"].to_numpy(dtype=float)
    load_values = load_settlement_table["Applied head load (kN)"].to_numpy(dtype=float)
    head_disp = float(movement_values[-1])
    movement_limit = 50.0
    crossed = np.where(movement_values >= movement_limit)[0]
    if len(crossed) and crossed[0] > 0:
        hi = int(crossed[0]); lo = hi - 1
        s0, s1 = float(movement_values[lo]), float(movement_values[hi])
        p0, p1 = float(load_values[lo]), float(load_values[hi])
        load_at_50mm = p0 + (movement_limit - s0) * (p1 - p0) / max(s1 - s0, 1.0e-12)
    elif len(crossed) and crossed[0] == 0:
        load_at_50mm = 0.0
    else:
        load_at_50mm = float("nan")

    # Capacity breakdown by soil layer.
    capacity_rows = []
    for li in range(4):
        ids = np.where(segment_layers == li)[0]
        if ids.size == 0:
            continue
        capacity_rows.append({
            "Soil layer": LAYER_NAMES[li],
            "Depth range (m)": f"{z[ids[0]]:.2f}–{z[ids[-1] + 1]:.2f}",
            "Mean effective overburden (kPa)": float(np.mean(sigma_eff_seg[ids])),
            "Friction angle phi (deg)": float(phi_values[li]),
            "Interface angle delta (deg)": float(np.mean(delta_seg[ids])),
            "K coefficient": float(np.mean(K_seg[ids])),
            "Mean ultimate unit shaft resistance (kPa)": float(np.mean(tau_ult[ids])),
            "Ultimate shaft resistance Qs (kN)": float(np.sum(shaft_capacity_segments[ids])),
        })
    capacity_rows.append({
        "Soil layer": "Pile toe",
        "Depth range (m)": f"{L:.2f} m",
        "Mean effective overburden (kPa)": float(sigma_tip),
        "Friction angle phi (deg)": float(phi_values[toe_layer]),
        "Interface angle delta (deg)": np.nan,
        "K coefficient": np.nan,
        "Mean ultimate unit shaft resistance (kPa)": float(q_toe_ult),
        "Ultimate shaft resistance Qs (kN)": float(Qb),
    })
    capacity_table = pd.DataFrame(capacity_rows)
    capacity_table.rename(columns={
        "Mean ultimate unit shaft resistance (kPa)": "Ultimate unit resistance (kPa)",
        "Ultimate shaft resistance Qs (kN)": "Ultimate resistance (kN)"
    }, inplace=True)

    # Load at each pile node at final load, plus axial force and shaft mobilisation.
    load_profile = np.r_[axial_force, max(final_toe_force, 0.0)]
    load_profile_depth = z
    depth_data_all_loads = pd.DataFrame(depth_profiles)
    stress_depth_all_loads = pd.DataFrame({
        "Depth (m)": z_mid,
        "Axial force at final load (kN)": axial_force,
        "Mobilized shaft resistance (kN)": final_shaft_force,
    })

    # Four clear result figures. These are derived from the solved FE degrees
    # of freedom and the t-z / Q-z spring forces; no target settlement is imposed.
    fig1, ax1 = plt.subplots(figsize=(8.5, 6.0), dpi=160)
    ax1.plot(axial_force, z_mid, "o-", linewidth=2.1, markersize=3.8)
    ax1.invert_yaxis(); ax1.set_xlabel("Pile axial force (kN)")
    ax1.set_ylabel("Depth below ground (m)")
    ax1.set_title("Axial load transfer along pile")
    ax1.grid(True, alpha=0.35, linestyle="--"); fig1.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(8.5, 6.0), dpi=160)
    ax2.plot(final_w * 1000.0, z, "o-", linewidth=2.1, markersize=3.8)
    ax2.invert_yaxis(); ax2.set_xlabel("Pile axial movement (mm)")
    ax2.set_ylabel("Depth below ground (m)")
    ax2.set_title("Pile displacement profile at applied load")
    ax2.grid(True, alpha=0.35, linestyle="--"); fig2.tight_layout()

    fig3, ax3 = plt.subplots(figsize=(9.5, 5.8), dpi=160)
    ax3.plot(load_values, movement_values, "o-", linewidth=2.2, markersize=5,
             label="Nonlinear pile load-transfer FE")
    ax3.axhline(50.0, color="black", linestyle="--", linewidth=1.5,
                label="50 mm permissible movement")
    ax3.scatter([P], [head_disp], marker="D", s=70, zorder=4,
                label=f"At {P:.0f} kN: {head_disp:.2f} mm")
    ax3.set_xlabel("Applied pile-head load (kN)"); ax3.set_ylabel("Pile-head settlement (mm)")
    ax3.set_title("Pile load–settlement response")
    ax3.grid(True, alpha=0.35, linestyle="--"); ax3.legend(); fig3.tight_layout()

    fig4, ax4 = plt.subplots(figsize=(8.5, 6.0), dpi=160)
    ax4.plot(tau_ult, z_mid, "k--", linewidth=1.8, label="Ultimate shaft friction")
    ax4.plot(tau_mobilized, z_mid, "o-", linewidth=2.0, markersize=3.8,
             label="Mobilized shaft friction")
    ax4.invert_yaxis(); ax4.set_xlabel("Unit shaft friction (kPa)")
    ax4.set_ylabel("Depth below ground (m)")
    ax4.set_title("Shaft friction mobilisation with depth")
    ax4.grid(True, alpha=0.35, linestyle="--"); ax4.legend(); fig4.tight_layout()

    return {
        "mode": "Compression", "P": P, "D": B, "L": L,
        "head_disp": head_disp, "load_at_50mm": load_at_50mm,
        "Qu": Qu, "Qs": Qs, "Qb": Qb, "pile_weight": Wp,
        "allowable": allowable_head_load, "demand": P,
        "capacity_ok": capacity_ok,
        "capacity_equation": "Qu = Qs + Qb; Qallow,head = Qu/FOS − Wp,eff",
        "elements": n_seg, "figs": [fig1, fig2, fig3, fig4],
        "load_settlement_table": load_settlement_table,
        "depth_data_all_loads": depth_data_all_loads,
        "stress_table": stress_table,
        "stress_depth_all_loads": stress_depth_all_loads,
        "spring_table": capacity_table,
        "soil_disp_table": pd.DataFrame(),
        "disp_table": pd.DataFrame({"Depth (m)": z, "Pile movement (mm)": final_w * 1000.0}),
        "Nq": Nq, "toe_unit_resistance": q_toe_ult,
        "effective_stress_at_tip": sigma_tip,
        "equivalent_diameter": d_eq,
        "t_z_peak_movement": z_peak,
        "interface_rule": interface_rule,
        "newton_iterations_last_step": final_iterations,
        "model_dimension": "1D axial finite-element load-transfer model",
        "soil_model": "Nonlinear API-style t-z shaft springs and Q-z toe spring",
        "pile_representation": "Solid square pile (B x B) represented by axial bar elements; actual perimeter 4B and area B²",
        "load_curve_method": "11 equilibrium solutions including pile self-weight and ten increasing head-load steps",
    }



def _define_elastic_soil_materials(E_values, nu_values):
    """Define one isotropic linear-elastic soil material per layer.

    This stable baseline deliberately avoids plastic yield iterations. E and nu
    control continuum settlement/stress; phi and c remain inputs to the separate
    analytical bearing/shaft/toe capacity checks only.
    """
    for li in range(4):
        E = float(E_values[li])
        nu = float(nu_values[li])
        if E <= 0.0 or not (0.0 < nu < 0.5):
            raise ValueError(f"Invalid E or Poisson ratio in soil layer {li + 1}.")
        ops.nDMaterial("ElasticIsotropic", int(li + 1), E, nu)


def _run_open_sees_load_targets(target_factors, progress_callback=None,
                                stage="Linear-elastic FEM solution"):
    """Advance a linear-elastic static model to requested load factors.

    No nonlinear material iterations or cutback loops are used. Each target is
    one direct linear solve, and a failed factor raises an explicit error.
    """
    try:
        ops.wipeAnalysis()
    except Exception:
        pass
    ops.constraints("Plain")
    ops.numberer("RCM")
    try:
        ops.system("UmfPack")
    except Exception:
        ops.system("BandGeneral")
    ops.test("NormUnbalance", 1.0e-8, 10, 0)
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")

    targets = list(target_factors)
    total_targets = max(len(targets), 1)
    for target_index, target in enumerate(targets, start=1):
        target = float(target)
        current = float(ops.getTime())
        dt = target - current
        if dt <= 1.0e-10:
            continue
        if progress_callback:
            progress_callback((target_index - 1) / total_targets,
                              f"{stage}: solving load factor {target:.3f}")
        ops.integrator("LoadControl", dt)
        ok = ops.analyze(1)
        if ok != 0:
            raise RuntimeError(
                f"{stage}: OpenSees linear solve failed at load factor {target:.4f} "
                f"(error flag {ok}). Check mesh, restraints and load distribution."
            )
        if progress_callback:
            progress_callback(target_index / total_targets,
                              f"{stage}: completed {target_index}/{total_targets} "
                              f"(load factor {target:.2f})")


def _stress_components_2d(ele_tag):
    resp = ops.eleResponse(int(ele_tag), "stresses")
    if resp is None:
        return np.array([np.nan, np.nan, np.nan], dtype=float)
    a = np.asarray(resp, dtype=float).reshape(-1)
    if a.size < 3 or a.size % 3 != 0:
        return np.array([np.nan, np.nan, np.nan], dtype=float)
    return np.nanmean(a.reshape(-1, 3), axis=0)


def run_shallow_geostudio(P, B, Df, WT, E_values, phi_values, c_values,
                          bearing_fos, permissible_settlement, failure_mode,
                          psi_values, k0_values, nu_values, gamma_bulk_values,
                          gamma_sat_values, progress_callback=None):
    """2D plane-strain, staged, linear-elastic shallow-foundation analysis."""
    domain_width = 20.0
    domain_depth = 45.0
    thickness = 1.0
    center_x = domain_width / 2.0
    x_left = center_x - float(B) / 2.0
    x_right = center_x + float(B) / 2.0
    if B <= 0 or x_left < 0 or x_right > domain_width:
        raise ValueError("Footing width must fit inside the 20 m analysis domain.")
    if Df <= 0 or Df >= domain_depth:
        raise ValueError("Footing embedment must be between 0 and 45 m.")
    if WT < 0 or WT > domain_depth:
        raise ValueError("Groundwater-table depth must be between 0 and 45 m.")

    # Locally refined shallow-footing mesh: 0.25 m near the footing and
    # through the upper 15 m, with 0.5 m spacing in the far field/deep zone.
    # This improves the stress contours without changing the analysis domain.
    x_fine_left = max(0.0, x_left - 4.0)
    x_fine_right = min(domain_width, x_right + 4.0)
    x = np.unique(np.round(np.r_[
        np.arange(0.0, domain_width + 0.25, 0.5),
        np.arange(x_fine_left, x_fine_right + 0.125, 0.25),
        x_left, x_right, center_x], 8))
    depths = np.unique(np.round(np.r_[
        np.arange(0.0, domain_depth + 0.25, 0.5),
        np.arange(0.0, min(15.0, domain_depth) + 0.125, 0.25),
        float(Df), float(WT), 3.0, 24.0, 39.0, 45.0], 8))
    y = np.sort(-depths)  # bottom to ground surface
    nx, ny = len(x), len(y)

    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)
    _define_elastic_soil_materials(E_values, nu_values)
    # Use direct soil materials. Retain the gravity-stage stress state and
    # measure foundation movements relative to the post-gravity displacement.
    # This avoids the InitialStateAnalysis command's native-crash issue in
    # some OpenSeesPy 3.8.0 builds.

    node = np.zeros((nx, ny), dtype=int)
    node_xy = {}
    tag = 1
    for j, yy in enumerate(y):
        for i, xx in enumerate(x):
            node[i, j] = tag
            node_xy[tag] = (float(xx), float(yy))
            ops.node(int(tag), float(xx), float(yy))
            # Match GeoStudio: side boundaries restrained horizontally; base fixed in X and Y.
            fix_x = int(i == 0 or i == nx - 1 or j == 0)
            fix_y = int(j == 0)
            in_excavation = (yy > -float(Df) + 1.0e-8 and
                             x_left - 1.0e-8 <= xx <= x_right + 1.0e-8)
            if in_excavation:
                fix_x, fix_y = 1, 1
            ops.fix(int(tag), int(fix_x), int(fix_y))
            tag += 1

    elements = []
    triangles = []
    e_centres = []
    e_depths = []
    e_tags = []
    etag = 1
    for j in range(ny - 1):
        y0, y1 = float(y[j]), float(y[j + 1])
        for i in range(nx - 1):
            x0, x1 = float(x[i]), float(x[i + 1])
            xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            depth_mid = -ym
            if depth_mid < Df - 1.0e-8 and x_left < xm < x_right:
                continue  # remove soil above the embedded footing base
            li = layer_index(depth_mid)
            n1, n2 = int(node[i, j]), int(node[i + 1, j])
            n3, n4 = int(node[i + 1, j + 1]), int(node[i, j + 1])
            ops.element("quad", int(etag), n1, n2, n3, n4,
                        float(thickness), "PlaneStrain", int(li + 1),
                        0.0, 0.0, 0.0, 0.0)
            elements.append((int(etag), i, j, li))
            triangles.append([n1 - 1, n2 - 1, n3 - 1])
            triangles.append([n1 - 1, n3 - 1, n4 - 1])
            e_centres.append(xm)
            e_depths.append(depth_mid)
            e_tags.append(int(etag))
            etag += 1

    # Geostatic initialization: vertical effective self-weight in the 2D section.
    geo_loads = {}
    for et, i, j, li in elements:
        x0, x1 = float(x[i]), float(x[i + 1])
        y0, y1 = float(y[j]), float(y[j + 1])
        dep_mid = -0.5 * (y0 + y1)
        li_mid = layer_index(dep_mid)
        gamma = (float(gamma_bulk_values[li_mid]) if dep_mid <= WT
                 else max(float(gamma_sat_values[li_mid]) - GAMMA_W, 0.1))
        area = (x1 - x0) * (y1 - y0) * thickness
        fnode = -gamma * area / 4.0
        for nd in (int(node[i, j]), int(node[i + 1, j]),
                   int(node[i + 1, j + 1]), int(node[i, j + 1])):
            geo_loads.setdefault(nd, [0.0, 0.0])[1] += fnode

    # Both vertical side boundaries are fixed in X. Applying K0 forces to those
    # same restrained DOFs would be taken as support reactions, not as soil
    # tractions. Lateral response is therefore produced by plane-strain side
    # restraint and Poisson's ratio; K0 values are retained as reference inputs.

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for nd, force in geo_loads.items():
        ops.load(int(nd), float(force[0]), float(force[1]))
    geo_progress = (lambda f, m: progress_callback(0.03 + 0.22 * f, m)) if progress_callback else None
    _run_open_sees_load_targets([1.0],
                                progress_callback=geo_progress,
                                stage="Gravity / geostatic stress")
    gravity_disp = {int(nd): np.asarray(ops.nodeDisp(int(nd)), dtype=float).copy()
                    for nd in node.ravel()}
    stress_initial = {et: _stress_components_2d(et) for et in e_tags}
    ops.loadConst("-time", 0.0)

    # Apply the footing pressure as consistent line loads to the base nodes.
    pressure = float(P) / (float(B) ** 2)
    j_base = int(np.argmin(np.abs(y + float(Df))))
    base_loads = {}
    for i in range(nx - 1):
        if x[i] >= x_left - 1.0e-8 and x[i + 1] <= x_right + 1.0e-8:
            segment = float(x[i + 1] - x[i])
            f = -pressure * segment * thickness / 2.0
            for nd in (int(node[i, j_base]), int(node[i + 1, j_base])):
                base_loads[nd] = base_loads.get(nd, 0.0) + f
    if not base_loads:
        raise RuntimeError("No footing-base elements were created. Check the footing width and mesh.")

    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    for nd, fy in base_loads.items():
        ops.load(int(nd), 0.0, float(fy))

    # Keep true solved values at each load increment; no proportional extrapolation.
    factors = np.linspace(0.10, 1.0, 10)
    load_rows = [{"Load (kN)": 0.0, "Gross pressure (kPa)": 0.0,
                  "Maximum settlement (mm)": 0.0, "Average settlement (mm)": 0.0}]
    settlement_depth = {"Depth below ground (m)": (-y).astype(float)}
    stress_depth = None
    step_profiles = []
    final_disp = None
    final_stress = None
    center_i = int(np.argmin(np.abs(x - center_x)))
    base_indices = [i for i, xx in enumerate(x)
                    if x_left - 1.0e-8 <= xx <= x_right + 1.0e-8]
    depth_stress_indices = [idx for idx, (xx, dd) in enumerate(zip(e_centres, e_depths))
                            if abs(xx - center_x) <= 0.51 and dd >= Df - 1.0e-8]
    if not depth_stress_indices:
        depth_stress_indices = [idx for idx, dd in enumerate(e_depths) if dd >= Df - 1.0e-8]

    for step_i, factor in enumerate(factors, start=1):
        # Advance from previous factor to this target; each step is solved by FE.
        if progress_callback:
            progress_callback(0.25 + 0.75 * (step_i - 1) / len(factors),
                              f"Solving footing load increment {step_i}/{len(factors)}...")
            step_progress = lambda f, m: progress_callback(
                0.25 + 0.75 * ((step_i - 1 + f) / len(factors)),
                f"Footing increment {step_i}/{len(factors)}: {m}")
        else:
            step_progress = None
        _run_open_sees_load_targets([float(factor)],
                                    progress_callback=step_progress,
                                    stage=f"Footing loading step {step_i}/{len(factors)}")
        disp_grid = np.zeros((ny, nx), dtype=float)
        for j in range(ny):
            for i in range(nx):
                nd = int(node[i, j])
                now = np.asarray(ops.nodeDisp(nd), dtype=float)
                base = gravity_disp[nd]
                delta_down_mm = -(float(now[1]) - float(base[1])) * 1000.0
                disp_grid[j, i] = delta_down_mm
        base_values = disp_grid[j_base, base_indices]
        max_set = float(np.max(base_values))
        avg_set = float(np.mean(base_values))
        load_i = float(P) * float(factor)
        load_rows.append({"Load (kN)": load_i,
                          "Gross pressure (kPa)": load_i / (B * B),
                          "Maximum settlement (mm)": max_set,
                          "Average settlement (mm)": avg_set})
        step_profiles.append(disp_grid[:, center_i].copy())
        settlement_depth[f"{load_i:.2f} kN | Settlement (mm)"] = disp_grid[:, center_i].copy()

        # Record centreline vertical stress increment for this load level.
        dep_map = {}
        for idx in depth_stress_indices:
            et = e_tags[idx]
            now_stress = _stress_components_2d(et)
            dsv = -(float(now_stress[1]) - float(stress_initial[et][1]))
            dep = round(float(e_depths[idx]), 6)
            dep_map.setdefault(dep, []).append(dsv)
        if dep_map:
            ordered_depths = sorted(dep_map)
            row_values = [float(np.nanmean(dep_map[d])) for d in ordered_depths]
            if stress_depth is None:
                stress_depth = {"Depth below ground (m)": np.asarray(ordered_depths, dtype=float)}
            stress_depth[f"{load_i:.2f} kN | Δσv (kPa)"] = np.asarray(row_values, dtype=float)

        final_disp = disp_grid
        if progress_callback:
            progress_callback(0.25 + 0.75 * step_i / len(factors),
                              f"Footing loading: solved increment {step_i}/{len(factors)} "
                              f"({load_i:.0f} kN)")
        if step_i == len(factors):
            final_stress = {}
            for idx, et in enumerate(e_tags):
                s_now = _stress_components_2d(et)
                s_ini = stress_initial[et]
                final_stress[et] = -(float(s_now[1]) - float(s_ini[1]))

    # Actual final output profiles and tables.
    final_base = final_disp[j_base, base_indices]
    average_settlement = float(np.mean(final_base))
    maximum_settlement = float(np.max(final_base))
    depth_table = pd.DataFrame({
        "Depth below ground (m)": (-y).astype(float),
        "Centreline downward displacement (mm)": final_disp[:, center_i].astype(float)
    })

    e_x = np.asarray(e_centres, dtype=float)
    e_d = np.asarray(e_depths, dtype=float)
    e_s = np.asarray([final_stress[et] for et in e_tags], dtype=float)
    # Mean vertical stress increment beneath the footing width at each element depth.
    stress_profile = {}
    for idx, dep in enumerate(e_d):
        if dep >= Df - 1.0e-8 and abs(e_x[idx] - center_x) <= max(B / 2.0, 0.5):
            stress_profile.setdefault(round(float(dep), 6), []).append(float(e_s[idx]))
    stress_depths_final = sorted(stress_profile)
    stress_values_final = [float(np.nanmean(stress_profile[d])) for d in stress_depths_final]
    stress_table = pd.DataFrame({
        "Element midpoint depth (m)": stress_depths_final,
        "Mean vertical stress increment (kPa)": stress_values_final
    })

    # Find the permissible-settlement load only if an actual FE step brackets it.
    load_df = pd.DataFrame(load_rows)
    target = float(permissible_settlement)
    crossed = np.where(load_df["Maximum settlement (mm)"].to_numpy() >= target)[0]
    if len(crossed) and crossed[0] > 0:
        hi = int(crossed[0]); lo = hi - 1
        s0 = float(load_df.iloc[lo]["Maximum settlement (mm)"])
        s1 = float(load_df.iloc[hi]["Maximum settlement (mm)"])
        p0 = float(load_df.iloc[lo]["Load (kN)"])
        p1 = float(load_df.iloc[hi]["Load (kN)"])
        load_at_limit = p0 + (target - s0) * (p1 - p0) / max(s1 - s0, 1.0e-12)
    elif len(crossed) and crossed[0] == 0:
        load_at_limit = 0.0
    else:
        load_at_limit = float("nan")  # target was not reached; no extrapolation
    pressure_at_limit = load_at_limit / (B * B) if np.isfinite(load_at_limit) else float("nan")

    base_layer = layer_index(float(Df))
    bearing = terzaghi_square_bearing(P, B, Df, WT, phi_values[base_layer],
                                      c_values[base_layer], bearing_fos,
                                      failure_mode=failure_mode)
    if np.isfinite(load_at_limit):
        combined_allowable = min(float(bearing["allowable_load"]), float(load_at_limit))
    else:
        combined_allowable = float("nan")
    settlement_status = ("Within permissible settlement" if maximum_settlement <= target
                         else "Exceeds permissible settlement")

    # Smooth display of the actual FEM nodal displacement field. The mesh-based
    # displacement values remain unchanged; interpolation only removes coarse
    # element/triangle banding from the rendered contour image.
    node_order = [int(node[i, j]) for j in range(ny) for i in range(nx)]
    all_node_x = np.asarray([node_xy[nd][0] for nd in node_order], dtype=float)
    all_node_d = np.asarray([-node_xy[nd][1] for nd in node_order], dtype=float)
    node_values = np.asarray([final_disp[j, i] for j in range(ny) for i in range(nx)], dtype=float)
    plot_x = np.linspace(0.0, domain_width, 360)
    plot_depth = np.linspace(0.0, domain_depth, 270)
    Xdisp, Ddisp = np.meshgrid(plot_x, plot_depth)
    valid_disp_nodes = np.isfinite(node_values)
    try:
        disp_field_plot = griddata((all_node_x[valid_disp_nodes], all_node_d[valid_disp_nodes]),
                                   node_values[valid_disp_nodes],
                                   (Xdisp, Ddisp), method="cubic")
        if not np.isfinite(disp_field_plot).any():
            raise ValueError("Cubic displacement interpolation returned no valid values")
    except Exception:
        disp_field_plot = griddata((all_node_x[valid_disp_nodes], all_node_d[valid_disp_nodes]),
                                   node_values[valid_disp_nodes],
                                   (Xdisp, Ddisp), method="linear")
    disp_field_plot = np.clip(disp_field_plot, float(np.nanmin(node_values)),
                              float(np.nanmax(node_values)))
    excavation_mask = ((Xdisp >= x_left - 1.0e-8) &
                       (Xdisp <= x_right + 1.0e-8) & (Ddisp < Df - 1.0e-8))
    disp_field_plot[excavation_mask] = np.nan
    disp_valid = disp_field_plot[np.isfinite(disp_field_plot)]
    disp_max = max(float(np.nanmax(disp_valid)) if disp_valid.size else 0.0, target, 1.0)
    fig_disp, ax = plt.subplots(figsize=(10.0, 6.5), dpi=170)
    cf = ax.contourf(Xdisp, Ddisp, np.ma.masked_invalid(disp_field_plot),
                     levels=np.linspace(0.0, disp_max, 100), cmap="turbo", extend="max", antialiased=True)
    ax.invert_yaxis()
    ax.plot([x_left, x_right], [Df, Df], "w--", linewidth=2.0, label="Footing base")
    ax.set_xlabel("Horizontal distance, X (m)")
    ax.set_ylabel("Depth below ground (m)")
    for layer_depth in (3.0, 24.0, 39.0):
        ax.axhline(layer_depth, color="white", linewidth=0.8, alpha=0.55, linestyle=":")
    ax.set_title("Shallow foundation — settlement contour distribution")
    ax.legend(loc="upper right")
    fig_disp.colorbar(cf, ax=ax, label="Downward displacement increment (mm)")
    fig_disp.tight_layout()

    # Interpolate the actual element-centred stress increments to a fine plotting
    # grid. This removes the visible row/column striping of the coarse FE mesh.
    # No stresses are averaged, rescaled or changed in the reported numerical results.
    Xstress, Dstress = np.meshgrid(plot_x, plot_depth)
    # Convert discontinuous element-centred stresses into area-weighted nodal
    # display values, then use smooth cubic interpolation for the figure only.
    nodal_stress_sum = np.zeros(nx * ny, dtype=float)
    nodal_stress_weight = np.zeros(nx * ny, dtype=float)
    for idx, (et, i, j, li) in enumerate(elements):
        value = float(e_s[idx])
        if not np.isfinite(value):
            continue
        element_area = float((x[i + 1] - x[i]) * (y[j + 1] - y[j]))
        for ii, jj in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
            flat = int(jj * nx + ii)
            nodal_stress_sum[flat] += value * element_area
            nodal_stress_weight[flat] += element_area
    nodal_stress = np.divide(nodal_stress_sum, nodal_stress_weight,
                             out=np.full_like(nodal_stress_sum, np.nan),
                             where=nodal_stress_weight > 0)
    valid_stress_nodes = np.isfinite(nodal_stress)
    try:
        stress_field_plot = griddata((all_node_x[valid_stress_nodes], all_node_d[valid_stress_nodes]),
                                     nodal_stress[valid_stress_nodes],
                                     (Xstress, Dstress), method="cubic")
        if not np.isfinite(stress_field_plot).any():
            raise ValueError("Cubic stress interpolation returned no valid values")
    except Exception:
        stress_field_plot = griddata((all_node_x[valid_stress_nodes], all_node_d[valid_stress_nodes]),
                                     nodal_stress[valid_stress_nodes],
                                     (Xstress, Dstress), method="linear")
    valid_nodal_values = nodal_stress[valid_stress_nodes]
    stress_field_plot = np.clip(stress_field_plot, float(np.nanmin(valid_nodal_values)),
                                float(np.nanmax(valid_nodal_values)))
    stress_field_plot[excavation_mask] = np.nan
    valid_stress = stress_field_plot[np.isfinite(stress_field_plot)]
    stress_min = float(np.min(valid_stress)) if valid_stress.size else 0.0
    stress_max = float(np.max(valid_stress)) if valid_stress.size else 1.0
    if stress_max - stress_min < 1.0e-9:
        stress_max = stress_min + 1.0
    fig_stress, ax2 = plt.subplots(figsize=(10.0, 6.5), dpi=170)
    cf2 = ax2.contourf(Xstress, Dstress, np.ma.masked_invalid(stress_field_plot),
                       levels=np.linspace(stress_min, stress_max, 100), cmap="turbo", extend="both", antialiased=True)
    ax2.invert_yaxis()
    ax2.plot([x_left, x_right], [Df, Df], color="white", linestyle="--", linewidth=2.0,
             label="Footing base")
    ax2.set_xlim(0.0, domain_width)
    ax2.set_ylim(0.0, domain_depth)
    ax2.set_xlabel("Horizontal distance, X (m)")
    ax2.set_ylabel("Depth below ground (m)")
    for layer_depth in (3.0, 24.0, 39.0):
        ax2.axhline(layer_depth, color="white", linewidth=0.8, alpha=0.55, linestyle=":")
    ax2.set_title("Shallow foundation — vertical stress contour distribution")
    ax2.legend(loc="upper right")
    fig_stress.colorbar(cf2, ax=ax2, label="Compressive Δσv (kPa)")
    fig_stress.tight_layout()

    displacement_field = pd.DataFrame(final_disp,
        columns=[f"X={v:.3f} m" for v in x])
    displacement_field.insert(0, "Depth below ground (m)", (-y).astype(float))
    stress_field = pd.DataFrame({"X centre (m)": e_x,
                                 "Depth below ground (m)": e_d,
                                 "Vertical stress increment (kPa)": e_s})

        # No hard-coded GeoStudio match is reported; this elastic baseline
    # requires an independent, like-for-like comparison before validation.
    geo_reference = None

    return {
        "P": float(P), "B": float(B), "Df": float(Df), "pressure": pressure,
        "avg_set": average_settlement, "max_set": maximum_settlement,
        "geostudio_reference": geo_reference,
        "bearing": bearing, "elements": len(elements), "figs": [fig_disp, fig_stress],
        "depth_table": depth_table, "stress_table": stress_table,
        "displacement_field": displacement_field, "stress_field": stress_field,
        "load_settlement_table": load_df,
        "depth_data_all_loads": pd.DataFrame(settlement_depth),
        "stress_depth_all_loads": pd.DataFrame(stress_depth) if stress_depth else pd.DataFrame(),
        "permissible_settlement": target,
        "load_at_permissible_settlement": load_at_limit,
        "pressure_at_permissible_settlement": pressure_at_limit,
        "settlement_status": settlement_status,
        "combined_allowable_load": combined_allowable,
        "model_dimension": "2D plane strain",
        "soil_model": "Linear elastic isotropic continuum",
        "k0_values": list(map(float, k0_values)),
    }


def run_shallow_with_limit(P, B, Df, WT, E_values, phi_values, c_values,
                           bearing_fos, permissible_settlement, failure_mode,
                           progress_callback=None):
    """Route shallow-footing runs to the 2D linear-elastic plane-strain model."""
    return run_shallow_geostudio(
        P, B, Df, WT, E_values, phi_values, c_values,
        bearing_fos, permissible_settlement, failure_mode,
        DILATION_VALUES, K0_VALUES, NU, GAMMA_BULK, GAMMA_SAT,
        progress_callback=progress_callback
    )



# -------------------------- USER INTERFACE --------------------------
st.title("Foundation Analysis — Shallow FEM and Pile Load Transfer")
st.caption("Shallow footing: 2D OpenSeesPy continuum FEM | Pile: axial finite-element model with nonlinear t-z / Q-z soil springs")

with st.sidebar:
    st.header("Foundation type")
    foundation_type = st.radio("Select analysis", ["Shallow foundation", "Pile foundation"])
    st.header("Soil profile")
    E_values, phi_values, c_values = [], [], []
    nu_values, gamma_bulk_values, gamma_sat_values = [], [], []
    for i, name in enumerate(LAYER_NAMES):
        with st.expander(name, expanded=(i == 0)):
            E_values.append(st.number_input(f"Young's modulus E{i+1} (kPa)", value=float(DEFAULT_E[i]), min_value=100.0, key=f"E_{i}"))
            phi_values.append(st.number_input(f"Friction angle phi{i+1} (degrees)", value=float(DEFAULT_PHI[i]), min_value=0.0, max_value=50.0, key=f"phi_{i}"))
            c_values.append(st.number_input(f"Cohesion c{i+1} (kPa)", value=float(DEFAULT_C[i]), min_value=0.0, key=f"c_{i}"))
            nu_values.append(st.number_input(f"Poisson's ratio nu{i+1}", value=float(NU[i]), min_value=0.05, max_value=0.49, step=0.01, key=f"nu_{i}"))
            gamma_bulk_values.append(st.number_input(f"Bulk unit weight gamma{i+1} (kN/m3)", value=float(GAMMA_BULK[i]), min_value=5.0, max_value=30.0, step=0.1, key=f"gb_{i}"))
            gamma_sat_values.append(st.number_input(f"Saturated unit weight gamma_sat{i+1} (kN/m3)", value=float(GAMMA_SAT[i]), min_value=5.0, max_value=30.0, step=0.1, key=f"gs_{i}"))
    NU = nu_values
    GAMMA_BULK = gamma_bulk_values
    GAMMA_SAT = gamma_sat_values
    st.caption("Shallow footing analysis uses E and Poisson's ratio in the 2D elastic continuum FEM. The pile load-transfer analysis uses layer friction angle, cohesion, effective overburden and pile modulus in an axial finite-element t-z / Q-z model; the soil E inputs are not used by the API-style pile springs.")
    WT = st.number_input("Groundwater-table depth below ground (m)", value=3.0, min_value=0.0, max_value=45.0, step=0.5)
    st.divider()
    if foundation_type == "Shallow foundation":
        st.header("Footing inputs")
        P = st.number_input("Equivalent square-footing load P (kN)", value=750.0, min_value=1.0, step=50.0, help="Converted to q = P/B² and applied as pressure to the 2D plane-strain footing base; the model is a 1 m thick strip section.")
        B = st.number_input("Footing section width B (m)", value=2.0, min_value=0.5, max_value=8.0, step=0.1, help="2D plane-strain equivalent section of the 2 m × 2 m square footing; this is not a full 3D square-footing solution.")
        Df = st.number_input("Foundation depth Df (m)", value=1.0, min_value=0.1, max_value=20.0, step=0.1)
        permissible_settlement = st.number_input("Permissible maximum settlement (mm)", value=50.0, min_value=1.0, max_value=200.0, step=1.0)
        bearing_fos = st.number_input("Bearing-capacity FOS", value=2.5, min_value=1.0, max_value=5.0, step=0.1)
        base_layer_for_mode = layer_index(float(Df))
        failure_mode = "Local shear" if float(phi_values[base_layer_for_mode]) < 29.0 else "General shear"
        run = st.button("Run shallow foundation FEM", type="primary", use_container_width=True)
    else:
        st.header("Pile inputs")
        P = st.number_input("Applied pile-head load P (kN)", value=2000.0, min_value=1.0, step=100.0,
                             key="pile_head_load_total_kN", help="Total axial load on one solid square pile. For B = 1 m, the cross-sectional area is 1 m²; this is not a line load in kN/m.")
        pile_type = st.selectbox("Pile installation type", ["Bored cast-in-situ", "Driven"])
        Dpile = st.number_input("Square pile width B (m)", value=1.00, min_value=0.20, max_value=2.0, step=0.05,
                                 key="pile_square_width_B1m", help="The pile section is assumed square: area = B² and perimeter = 4B.")
        Lpile = st.number_input("Pile embedded length L (m)", value=30.0, min_value=2.0, max_value=30.0, step=1.0,
                                key="pile_embedded_length_L30m", help="Default and maximum pile length = 30 m.")
        Ep = st.number_input("Pile Young's modulus Ep (kPa)", value=30000000.0, min_value=100000.0, step=1000000.0)
        gamma_pile = st.number_input("Pile unit weight (kN/m³)", value=25.0, min_value=15.0, max_value=30.0, step=0.5)
        fos = st.number_input("Pile capacity FOS", value=3.0, min_value=2.5, max_value=5.0, step=0.1)
        run = st.button("Run pile load-transfer analysis", type="primary", use_container_width=True)

if run:
    progress_bar = st.progress(0)
    progress_text = st.empty()

    def update_fem_progress(fraction, message):
        progress_bar.progress(int(max(0.0, min(1.0, float(fraction))) * 100))
        progress_text.caption(message)

    try:
        update_fem_progress(0.01, "Preparing the selected foundation finite-element model...")
        if foundation_type == "Shallow foundation":
            result = run_shallow_with_limit(
                P, B, Df, WT, E_values, phi_values, c_values,
                bearing_fos, permissible_settlement, failure_mode,
                progress_callback=update_fem_progress
            )
        else:
            result = run_pile_tz_fem(
                P, Dpile, Lpile, Ep, gamma_pile, pile_type,
                WT, E_values, phi_values, c_values, fos,
                gamma_bulk_values=GAMMA_BULK, gamma_sat_values=GAMMA_SAT,
                progress_callback=update_fem_progress
            )
        st.session_state["result"] = result
        st.session_state["result_type"] = foundation_type
        progress_bar.progress(100)
        progress_text.caption("FEM analysis completed successfully.")
    except Exception as e:
        progress_text.empty()
        st.error(f"Analysis stopped: {e}")

if "result" in st.session_state and st.session_state.get("result_type") == foundation_type:
    r = st.session_state["result"]
    st.divider()
    if foundation_type == "Shallow foundation":
        bc = r["bearing"]
        st.header("SHALLOW FOUNDATION — FEM RESULTS")
        st.subheader("Analysis summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Applied gross pressure", f"{r['pressure']:.2f} kPa")
        c2.metric("Net safe bearing pressure", f"{bc['q_safe_net']:.2f} kPa")
        c3.metric("Maximum settlement at applied load", f"{abs(r['max_set']):.2f} mm")
        c4, c5, c6 = st.columns(3)
        c4.metric("Shear-capacity check", "PASS" if bc["bearing_ok"] else "EXCEEDS", delta="Applied net pressure vs net safe capacity")
        c5.metric("Settlement check", "WITHIN LIMIT" if r["max_set"] <= r["permissible_settlement"] else "EXCEEDS LIMIT",
                  delta=f"Limit = {r['permissible_settlement']:.1f} mm")
        c6.metric("Load at permissible settlement", f"{r['load_at_permissible_settlement']:.1f} kN"
                  if np.isfinite(r["load_at_permissible_settlement"]) else "Check FEM displacement")
        st.caption(f"Net applied pressure = {bc['q_applied_net']:.2f} kPa | Net safe bearing pressure = {bc['q_safe_net']:.2f} kPa | "
                   f"Gross pressure at settlement limit = {r['pressure_at_permissible_settlement']:.2f} kPa"
                   if np.isfinite(r["pressure_at_permissible_settlement"]) else "Settlement-limit load could not be estimated.")
        st.subheader("Shallow footing: settlement and vertical-stress contours")
        left, right = st.columns(2)
        with left:
            st.pyplot(r["figs"][1], use_container_width=True)
        with right:
            st.pyplot(r["figs"][0], use_container_width=True)
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            r["load_settlement_table"].to_excel(writer, sheet_name="Load_Settlement", index=False)
            r["depth_data_all_loads"].to_excel(writer, sheet_name="Settlement_vs_Depth", index=False)
            if not r.get("stress_depth_all_loads", pd.DataFrame()).empty:
                r["stress_depth_all_loads"].to_excel(writer, sheet_name="Stress_vs_Depth", index=False)
            for worksheet in writer.book.worksheets:
                worksheet.freeze_panes = "B2"
                worksheet.auto_filter.ref = worksheet.dimensions
                for column_cells in worksheet.columns:
                    max_length = max((len(str(cell.value)) if cell.value is not None else 0) for cell in column_cells)
                    worksheet.column_dimensions[column_cells[0].column_letter].width = min(max(max_length + 2, 14), 34)
        st.download_button("Download Excel results", data=buffer.getvalue(),
                           file_name="Shallow_Foundation_Load_Settlement_Results.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
        influence_bottom = Df + B
        if any(Df < boundary < influence_bottom for boundary in LAYER_BOUNDS[1:-1]):
            st.warning("The footing influence zone crosses a soil-layer boundary. The displayed IS 6403 check uses the layer at footing-base level; verify the layered profile separately before design.")
        st.info("Shallow footing model: 2D plane-strain, 20 m × 45 m, four soil layers, gravity followed by footing loading. The mesh is locally refined to 0.25 m near the footing and through the upper 15 m; contour interpolation is for visual clarity only. The footing represents a 1 m-thick strip section, not a full 3D square footing. Soil response is linear elastic; friction angle and cohesion are used separately for the bearing-capacity check.")
    else:
        st.header("PILE FOUNDATION — FEM RESULTS")
        st.caption(f"Analysed square pile: B = {r['D']:.2f} m | L = {r['L']:.2f} m | Total pile-head load = {r['P']:.0f} kN | Area = {r['D']**2:.2f} m² | Perimeter = {4*r['D']:.2f} m")
        st.subheader("Pile analysis summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Ultimate axial capacity, Qᵤ", f"{r['Qu']:.1f} kN")
        c2.metric("Allowable head load, Qₐₗₗₒw", f"{r['allowable']:.1f} kN")
        movement_name = "Pile-head settlement" if r["mode"] == "Compression" else "Pile-head uplift movement"
        c3.metric(movement_name, f"{r['head_disp']:.2f} mm")
        c4, c5, c6 = st.columns(3)
        c4.metric("Axial capacity check", "PASS" if r["capacity_ok"] else "EXCEEDS", delta=f"Applied head load = {r['demand']:.1f} kN")
        c5.metric("50 mm settlement check", "WITHIN" if r["head_disp"] <= 50.0 else "EXCEEDS",
                  delta=f"Calculated movement = {r['head_disp']:.2f} mm")
        c6.metric("Load at 50 mm movement", f"> {r['P']:.0f} kN (not reached)" if r["head_disp"] <= 50.0 else (f"{r['load_at_50mm']:.0f} kN" if np.isfinite(r['load_at_50mm']) else "Not reached"))
        st.caption("The displayed movement is calculated from the nonlinear shaft t-z springs, toe Q-z spring and pile axial bar elements. The 50 mm criterion is checked against the calculated head settlement; the result is not forced to pass.")
        st.caption(r["capacity_equation"] + f" | FOS = {fos:.2f} | Effective pile self-weight Wₚ = {r['pile_weight']:.1f} kN | t-z peak movement = {r['t_z_peak_movement']*1000:.2f} mm")
        st.subheader("Pile axial load-transfer and movement results")
        left, right = st.columns(2)
        with left:
            st.pyplot(r["figs"][0], use_container_width=True)
        with right:
            st.pyplot(r["figs"][1], use_container_width=True)
        st.pyplot(r["figs"][2], use_container_width=True)
        st.pyplot(r["figs"][3], use_container_width=True)
        st.subheader("Finite-element load–settlement values at each load increment")
        st.dataframe(r["load_settlement_table"], use_container_width=True, hide_index=True)
        st.subheader("Shaft and toe resistance by soil layer")
        st.dataframe(r["spring_table"], use_container_width=True, hide_index=True)
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            r["load_settlement_table"].to_excel(writer, sheet_name="Load_Settlement", index=False)
            r["depth_data_all_loads"].to_excel(writer, sheet_name="Settlement_vs_Depth", index=False)
            r["stress_table"].to_excel(writer, sheet_name="Stress_Increment", index=False)
            r["spring_table"].to_excel(writer, sheet_name="Pile_Springs", index=False)
            if not r.get("stress_depth_all_loads", pd.DataFrame()).empty:
                r["stress_depth_all_loads"].to_excel(writer, sheet_name="Stress_vs_Depth", index=False)
            for worksheet in writer.book.worksheets:
                worksheet.freeze_panes = "B2"
                worksheet.auto_filter.ref = worksheet.dimensions
                for column_cells in worksheet.columns:
                    max_length = max((len(str(cell.value)) if cell.value is not None else 0) for cell in column_cells)
                    worksheet.column_dimensions[column_cells[0].column_letter].width = min(max(max_length + 2, 14), 34)
        st.download_button("Download Excel results", data=buffer.getvalue(),
                           file_name="Pile_Foundation_Load_Settlement_Results.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
        st.info("Pile model: axial finite-element discretisation of a solid square pile, with nonlinear t-z shaft springs and a Q-z toe spring. Total applied pile-head load is in kN. The square section uses A = B² and perimeter = 4B; effective pile self-weight is included. Shaft resistance is estimated from effective overburden, friction angle, installation-dependent K and interface angle. The t-z curve uses the API RP2GEO sand normalised relationship (default zpeak = 1% of equivalent diameter); the toe Q-z curve follows the API sand end-bearing transfer curve. The toe capacity factor uses the classical Nq expression retained from the earlier application. This is a preliminary axial load-transfer model, not a 2D soil-continuum or full 3D analysis; verify shaft/toe parameters with the applicable design standard and, where required, a static pile load test. The soil Young's modulus inputs are used by the shallow continuum model, not by these empirical pile transfer curves.")
else:
    st.info("Select the foundation type, enter the soil/foundation properties in the sidebar, and run the analysis.")
