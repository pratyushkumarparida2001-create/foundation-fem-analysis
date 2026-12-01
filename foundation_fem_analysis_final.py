import streamlit as st
import numpy as np
import openseespy.opensees as ops
import matplotlib.pyplot as plt
import pandas as pd
import math
import io

st.set_page_config(page_title="Foundation FEM Analysis", layout="wide")

LAYER_NAMES = ["Loose sand (0–3 m)", "Medium sand (3–24 m)", "Dense sand (24–39 m)", "Very dense sand (39–45 m)"]
DEFAULT_E = [11937.0, 7384.8, 8519.1, 9149.4]
DEFAULT_PHI = [29.72, 31.35, 32.63, 33.33]
DEFAULT_C = [0.0, 0.0, 0.0, 0.0]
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
    """Piecewise effective overburden from the entered WT and stored unit weights."""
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


# IS 6403:1981 Table 1 bearing-capacity factors (phi, Nc, Nq, Ngamma)
IS6403_TABLE = np.array([
    [0.0, 5.14, 1.00, 0.00],
    [5.0, 6.49, 1.57, 0.45],
    [10.0, 8.35, 2.47, 1.22],
    [15.0, 10.98, 3.94, 2.65],
    [20.0, 14.83, 6.40, 5.39],
    [25.0, 20.72, 10.66, 10.88],
    [30.0, 30.14, 18.40, 22.40],
    [35.0, 46.12, 33.30, 48.03],
    [40.0, 75.31, 64.20, 109.41],
    [45.0, 138.88, 134.88, 271.76],
    [50.0, 266.89, 319.07, 762.89],
], dtype=float)


def bearing_factors_is6403(phi_deg):
    """Linearly interpolate Nc, Nq and Ngamma from IS 6403:1981 Table 1."""
    phi = float(phi_deg)
    if not 0.0 <= phi <= 50.0:
        raise ValueError("IS 6403 Table 1 interpolation is supported for phi from 0 to 50 degrees.")
    nc = float(np.interp(phi, IS6403_TABLE[:, 0], IS6403_TABLE[:, 1]))
    nq = float(np.interp(phi, IS6403_TABLE[:, 0], IS6403_TABLE[:, 2]))
    ng = float(np.interp(phi, IS6403_TABLE[:, 0], IS6403_TABLE[:, 3]))
    return nc, nq, ng


def water_table_factor_is6403(Df, B, WT):
    """IS 6403 W' correction for the gamma term."""
    if WT <= Df:
        return 0.5
    if WT >= Df + B:
        return 1.0
    return 0.5 + 0.5 * (WT - Df) / B


def terzaghi_square_bearing(P, B, Df, WT, phi_deg, cohesion, fos,
                             failure_mode="General shear"):
    """Square footing net bearing check following IS 6403:1981, clauses 5.1.1–5.1.2.

    Bearing factors are interpolated from Table 1. For local shear, the code's
    reduced friction angle phi' = atan(0.67 tan(phi)) is used before interpolation.
    The calculation uses the soil layer at footing-base level; layered influence
    effects are flagged separately in the user interface.
    """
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

    # Effective surcharge at the foundation base.
    q0 = sigma_v_effective(Df, WT)

    # Average total unit weight over the first B below the footing base.
    # W' is then applied to the gamma term as specified by IS 6403.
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

    # Square footing shape factors from IS 6403 Table 2.
    sc, sq, sg = 1.3, 1.2, 0.8
    # IS 6403:1981 depth factors are applied internally (no user checkbox).
    # Clause 5.1.2.2 uses sqrt(Nq), not sqrt(Nphi).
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

def make_grid(half, feature_width, pile=False, pile_length=None):
    if pile:
        f = max(float(feature_width), 0.30)
        # Compact 9 x 9 cross-section: refined around the pile and coarser
        # toward a boundary placed about 8 pile diameters from the axis.
        # This avoids the unnecessarily wide 2*L domain and 11 x 11 grid.
        # 7 x 7 cross-section: retain refinement around the pile while
        # reducing brick count and solve time.
        coords = [-half, -2*f, -f, 0.0, f, 2*f, half]
        x = np.unique(np.round(np.asarray(coords, dtype=float), 8))
        y = x.copy()
        # Keep 1 m pile/spring spacing. Extend the soil domain at least 6 m
        # below the toe (or 5D), but never beyond the defined 45 m profile.
        lp = float(pile_length)
        end_depth = min(45.0, lp + max(6.0, 5.0*f))
        pile_levels = list(np.arange(0.0, lp, 1.0)) + [lp]
        deep_levels = list(np.arange(lp + 3.0, end_depth, 3.0)) + [end_depth]
        layer_boundaries = [z for z in (3.0, 24.0, 39.0, 45.0) if z <= end_depth]
        depths = sorted(set([0.0] + layer_boundaries + pile_levels + deep_levels))
    else:
        bw = float(feature_width)
        x = np.unique(np.round(np.r_[np.linspace(-half, -bw/2, 5), np.linspace(-bw/2, bw/2, 9), np.linspace(bw/2, half, 5)], 8))
        y = x.copy()
        depths = sorted(set(
            list(np.arange(0.0, 3.01, 0.5)) +
            list(np.arange(3.0, 24.01, 3.0)) +
            list(np.arange(24.0, 39.01, 3.0)) +
            list(np.arange(39.0, 45.01, 1.5))
        ))
    return x, y, np.asarray(depths, dtype=float)


def build_soil_mesh(x, y, depths, E_values):
    """Build 3D elastic soil continuum. Returns node array and element map."""
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 3)
    for li in range(4):
        ops.nDMaterial("ElasticIsotropic", int(li+1), float(E_values[li]), float(NU[li]))

    nx, ny, nz = len(x), len(y), len(depths)
    node = np.zeros((nx, ny, nz), dtype=int)
    tag = 1
    for k, dep in enumerate(depths):
        zz = -float(dep)
        for j, yy in enumerate(y):
            for i, xx in enumerate(x):
                node[i, j, k] = tag
                ops.node(int(tag), float(xx), float(yy), zz)
                fix = [0, 0, 0]
                if i == 0 or i == nx-1:
                    fix[0] = 1
                if j == 0 or j == ny-1:
                    fix[1] = 1
                if k == nz-1:
                    fix = [1, 1, 1]
                ops.fix(int(tag), *[int(v) for v in fix])
                tag += 1

    elem_map = {}
    etag = 1
    for k in range(nz-1):
        dm = 0.5 * (depths[k] + depths[k+1])
        li = layer_index(dm)
        for j in range(ny-1):
            for i in range(nx-1):
                nds = [
                    int(node[i,j,k]), int(node[i+1,j,k]), int(node[i+1,j+1,k]), int(node[i,j+1,k]),
                    int(node[i,j,k+1]), int(node[i+1,j,k+1]), int(node[i+1,j+1,k+1]), int(node[i,j+1,k+1])
                ]
                ops.element("stdBrick", int(etag), *nds, int(li+1))
                elem_map[(i,j,k)] = int(etag)
                etag += 1
    return node, elem_map


def vertical_stress_slice(x, y, depths, elem_map, y_index):
    """Footing/pile-induced vertical stress increments on the y=0 section."""
    xc = 0.5 * (x[:-1] + x[1:])
    dc = 0.5 * (depths[:-1] + depths[1:])
    j_rows = [j for j in (y_index-1, y_index) if 0 <= j < len(y)-1]
    data = np.full((len(dc), len(xc)), np.nan)
    for k in range(len(dc)):
        for i in range(len(xc)):
            vals = []
            for j in j_rows:
                et = elem_map.get((i,j,k))
                if et is None:
                    continue
                resp = ops.eleResponse(int(et), "stresses")
                if resp is not None and len(resp) >= 6:
                    arr = np.asarray(resp, dtype=float).reshape(-1, 6)
                    vals.append(float(-np.mean(arr[:,2])))
            if vals:
                data[k,i] = float(np.mean(vals))
    return xc, dc, data


def solve_static(nsteps=50):
    """Solve with adaptive load increments and several robust nonlinear algorithms."""
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormDispIncr", 1.0e-7, 100, 0)
    ops.algorithm("NewtonLineSearch")
    ops.integrator("LoadControl", 1.0 / float(nsteps))
    ops.analysis("Static")

    target = 1.0
    step = 1.0 / float(nsteps)
    min_step = 1.0e-5
    attempts = 0
    while float(ops.getTime()) < target - 1.0e-10:
        attempts += 1
        if attempts > 20000:
            raise RuntimeError("Adaptive load stepping stopped: too many iterations. Reduce applied load or review pile-soil spring stiffness/capacity.")
        remaining = target - float(ops.getTime())
        step = min(step, remaining)
        converged = False
        algorithms = [
            ("NewtonLineSearch",),
            ("ModifiedNewton", "-initial"),
            ("KrylovNewton",),
            ("Newton",),
        ]
        for alg in algorithms:
            try:
                if alg[0] == "NewtonLineSearch":
                    ops.algorithm("NewtonLineSearch")
                elif alg[0] == "ModifiedNewton":
                    ops.algorithm("ModifiedNewton", "-initial")
                elif alg[0] == "KrylovNewton":
                    ops.algorithm("KrylovNewton")
                else:
                    ops.algorithm("Newton")
                ops.test("NormDispIncr", 1.0e-7, 120, 0)
                ops.integrator("LoadControl", step)
                if ops.analyze(1) == 0:
                    converged = True
                    break
            except Exception:
                pass
        if converged:
            step = min(step * 1.35, 0.05)
        else:
            # Failed trial step is reverted by OpenSees; retry at a smaller load increment.
            try:
                ops.revertToLastCommit()
            except Exception:
                pass
            step *= 0.5
            if step < min_step:
                raise RuntimeError("OpenSees could not converge even with adaptive load increments. The applied load may exceed the modelled shaft/toe spring resistance, or the pile-soil spring stiffness/mesh may need revision. Try a lower test load first; do not interpret a failed run as a capacity result.")


def solve_static_pile(nsteps=1):
    """Solve the pile's elastic load-transfer FEM in one stable linear step.

    Shaft/toe ultimate resistances are evaluated separately for the design
    capacity check. Keeping the FEM transfer springs elastic avoids a false
    convergence failure when a nonlinear spring reaches its yield plateau.
    """
    ops.constraints("Plain")
    ops.numberer("RCM")
    ops.system("UmfPack")
    ops.test("NormUnbalance", 1.0e-8, 100, 0)
    ops.algorithm("Linear")
    ops.integrator("LoadControl", 1.0)
    ops.analysis("Static")
    ok = ops.analyze(1)
    if ok != 0:
        # Retry with a different equation ordering and convergence test.
        ops.wipeAnalysis()
        ops.constraints("Plain")
        ops.numberer("Plain")
        ops.system("BandGeneral")
        ops.test("NormDispIncr", 1.0e-8, 100, 0)
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 1.0)
        ops.analysis("Static")
        ok = ops.analyze(1)
    if ok != 0:
        raise RuntimeError(
            "The linear pile FEM could not solve. Check soil stiffness, pile modulus, "
            "mesh dimensions and boundary conditions. No capacity result has been produced."
        )


def vertical_displacement_slice(x, y, depths, node, y_index):
    """Downward nodal displacement (mm) on the y=0 vertical section."""
    values = np.zeros((len(depths), len(x)), dtype=float)
    for k in range(len(depths)):
        for i in range(len(x)):
            values[k, i] = abs(float(ops.nodeDisp(int(node[i, y_index, k]))[2])) * 1000.0
    return values


def run_shallow(P, B, Df, WT, E_values, phi_values, c_values, bearing_fos,
                failure_mode="General shear"):
    """One 3D elastic FEM run at the applied load; clean section contours + depth data."""
    half = max(7.0, 3.5 * B)
    x, y, depths = make_grid(half, B, pile=False)
    depths = np.unique(np.r_[depths, float(Df)])

    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 3)
    for li in range(4):
        ops.nDMaterial("ElasticIsotropic", int(li + 1), float(E_values[li]), float(NU[li]))

    nx, ny, nz = len(x), len(y), len(depths)
    node = np.zeros((nx, ny, nz), dtype=int)
    tag = 1
    for k, dep in enumerate(depths):
        for j, yy in enumerate(y):
            for i, xx in enumerate(x):
                node[i, j, k] = tag
                ops.node(int(tag), float(xx), float(yy), -float(dep))
                in_cut = (dep < Df - 1e-8 and abs(xx) < B / 2 - 1e-8 and abs(yy) < B / 2 - 1e-8)
                if in_cut:
                    ops.fix(int(tag), 1, 1, 1)
                else:
                    fix = [int(i == 0 or i == nx - 1), int(j == 0 or j == ny - 1), int(k == nz - 1)]
                    ops.fix(int(tag), *fix)
                tag += 1

    elem_map = {}
    etag = 1
    for k in range(nz - 1):
        dm = 0.5 * (depths[k] + depths[k + 1])
        li = layer_index(dm)
        for j in range(ny - 1):
            for i in range(nx - 1):
                xm = 0.5 * (x[i] + x[i + 1]); ym = 0.5 * (y[j] + y[j + 1])
                if dm < Df - 1e-8 and abs(xm) < B / 2 and abs(ym) < B / 2:
                    continue
                nds = [int(node[i, j, k]), int(node[i + 1, j, k]), int(node[i + 1, j + 1, k]), int(node[i, j + 1, k]),
                       int(node[i, j, k + 1]), int(node[i + 1, j, k + 1]), int(node[i + 1, j + 1, k + 1]), int(node[i, j + 1, k + 1])]
                ops.element("stdBrick", int(etag), *nds, int(li + 1))
                elem_map[(i, j, k)] = int(etag)
                etag += 1

    base_k = int(np.argmin(np.abs(depths - Df)))
    pressure = float(P) / (float(B) ** 2)
    nodal_loads = {}
    for j in range(ny - 1):
        for i in range(nx - 1):
            if (x[i] >= -B / 2 - 1e-8 and x[i + 1] <= B / 2 + 1e-8 and
                    y[j] >= -B / 2 - 1e-8 and y[j + 1] <= B / 2 + 1e-8):
                area = float((x[i + 1] - x[i]) * (y[j + 1] - y[j]))
                force = -pressure * area / 4.0
                for nd in [node[i, j, base_k], node[i + 1, j, base_k], node[i + 1, j + 1, base_k], node[i, j + 1, base_k]]:
                    nodal_loads[int(nd)] = nodal_loads.get(int(nd), 0.0) + force

    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for nd, force in nodal_loads.items():
        ops.load(int(nd), 0.0, 0.0, float(force))
    solve_static(1)

    j0 = int(np.argmin(np.abs(y)))
    displacement_section = vertical_displacement_slice(x, y, depths, node, j0)
    xc, dc, stress = vertical_stress_slice(x, y, depths, elem_map, j0)

    # Maximum settlement under the footing at foundation-base nodes.
    surface_settlement = np.zeros((ny, nx), dtype=float)
    for j in range(ny):
        for i in range(nx):
            surface_settlement[j, i] = abs(float(ops.nodeDisp(int(node[i, j, base_k]))[2])) * 1000.0
    beneath = [surface_settlement[j, i] for j in range(ny) for i in range(nx)
               if abs(x[i]) <= B / 2 + 1e-8 and abs(y[j]) <= B / 2 + 1e-8]
    average_settlement = float(np.mean(beneath)) if beneath else 0.0
    maximum_settlement = float(np.max(beneath)) if beneath else 0.0

    # Bearing resistance is a separate IS 6403 shear check, not the elastic FEM material.
    base_layer = layer_index(float(Df))
    bearing = terzaghi_square_bearing(
        P, B, Df, WT, phi_values[base_layer], c_values[base_layer], bearing_fos,
        failure_mode=failure_mode
    )

    # Two clean GeoStudio-style vertical-section contour plots.
    fig_disp, ax = plt.subplots(figsize=(8.2, 5.0))
    cf = ax.contourf(x, depths, displacement_section, levels=22, cmap="viridis")
    ax.invert_yaxis()
    ax.plot([-B / 2, B / 2], [Df, Df], "w--", linewidth=2.0, label="Footing base")
    ax.set_xlabel("Horizontal distance, X (m)")
    ax.set_ylabel("Depth below ground (m)")
    ax.set_title("Vertical displacement distribution")
    ax.legend(loc="upper right")
    fig_disp.colorbar(cf, ax=ax, label="Downward displacement (mm)")
    fig_disp.tight_layout()

    fig_stress, ax2 = plt.subplots(figsize=(8.2, 5.0))
    cf2 = ax2.contourf(xc, dc, stress, levels=22, cmap="viridis")
    ax2.invert_yaxis()
    ax2.plot([-B / 2, B / 2], [Df, Df], "w--", linewidth=2.0, label="Footing base")
    ax2.set_xlabel("Horizontal distance, X (m)")
    ax2.set_ylabel("Depth below ground (m)")
    ax2.set_title("Vertical stress increment distribution")
    ax2.legend(loc="upper right")
    fig_stress.colorbar(cf2, ax=ax2, label="Compressive stress increment (kPa)")
    fig_stress.tight_layout()

    center_i = int(np.argmin(np.abs(x)))
    center_disp = np.abs(displacement_section[:, center_i])
    mean_stress = np.nanmean(stress, axis=1)
    depth_table = pd.DataFrame({
        "Depth below ground (m)": depths,
        "Centreline downward displacement (mm)": center_disp
    })
    stress_table = pd.DataFrame({
        "Element midpoint depth (m)": dc,
        "Mean vertical stress increment (kPa)": mean_stress
    })
    displacement_field = pd.DataFrame(displacement_section, columns=[f"X={v:.4f} m" for v in x])
    displacement_field.insert(0, "Depth below ground (m)", depths)
    stress_field = pd.DataFrame(stress, columns=[f"X={v:.4f} m" for v in xc])
    stress_field.insert(0, "Element midpoint depth (m)", dc)

    return {
        "P": float(P), "B": float(B), "Df": float(Df), "pressure": pressure,
        "avg_set": average_settlement, "max_set": maximum_settlement,
        "bearing": bearing, "elements": len(elem_map),
        "figs": [fig_disp, fig_stress],
        "depth_table": depth_table, "stress_table": stress_table,
        "displacement_field": displacement_field, "stress_field": stress_field,
        "displacement_section_raw": displacement_section,
        "stress_section_raw": stress, "x_nodes": x, "x_stress": xc,
        "depth_nodes": depths, "depth_stress": dc,
    }


def run_shallow_with_limit(P, B, Df, WT, E_values, phi_values, c_values,
                           bearing_fos, permissible_settlement, failure_mode):
    """One FEM run at applied load; linearly scales outputs to settlement limit.

    Scaling is exact for the current linear-elastic soil model. It is not a
    nonlinear load-stepping failure analysis.
    """
    result = run_shallow(P, B, Df, WT, E_values, phi_values, c_values,
                         bearing_fos, failure_mode)
    target = float(permissible_settlement)
    current_max = abs(float(result["max_set"]))
    result["max_set"] = current_max
    if current_max <= 0:
        load_at_limit = float("nan")
        scale = float("nan")
    else:
        scale = target / current_max
        load_at_limit = float(P) * scale

    result["permissible_settlement"] = target
    result["load_at_permissible_settlement"] = load_at_limit
    result["pressure_at_permissible_settlement"] = load_at_limit / (B * B) if np.isfinite(load_at_limit) else float("nan")
    result["settlement_status"] = "Within permissible settlement" if current_max <= target else "Exceeds permissible settlement"
    result["combined_allowable_load"] = min(result["bearing"]["allowable_load"], load_at_limit) if np.isfinite(load_at_limit) else float("nan")
    result["scale_to_limit"] = scale

    # Downloadable load-settlement curve: origin, applied load, and settlement-limit estimate.
    load_rows = []
    if np.isfinite(load_at_limit) and load_at_limit > 0:
        # 21 proportional load levels; response is scaled from the single linear-elastic FEM run.
        for load_i in np.linspace(0.0, load_at_limit, 21):
            settlement_i = current_max * (load_i / float(P))
            load_rows.append({"Load (kN)": float(load_i),
                              "Maximum settlement (mm)": float(settlement_i)})
    else:
        load_rows = [{"Load (kN)": 0.0, "Gross pressure (kPa)": 0.0, "Maximum settlement (mm)": 0.0},
                     {"Load (kN)": float(P), "Gross pressure (kPa)": float(P)/(B*B), "Maximum settlement (mm)": current_max}]
    result["load_settlement_table"] = pd.DataFrame(load_rows)

    # Build depth profiles at the same 21 load levels, from zero to the
    # existing permissible-settlement load. No above-limit applied-load case
    # is added separately to these exported tables.
    if np.isfinite(load_at_limit) and load_at_limit > 0 and float(P) > 0:
        export_loads = np.linspace(0.0, load_at_limit, 21)
        base_disp_depth = result["depth_table"]
        settlement_vs_depth = pd.DataFrame({
            "Depth below ground (m)": base_disp_depth.iloc[:, 0].astype(float)
        })
        base_stress_depth = result["stress_table"]
        stress_vs_depth = pd.DataFrame({
            "Depth below ground (m)": base_stress_depth.iloc[:, 0].astype(float)
        })

        for load_i in export_loads:
            load_factor = float(load_i) / float(P)
            settlement_col = f"{load_i:.2f} kN | Settlement (mm)"
            stress_col = f"{load_i:.2f} kN | Stress increment (kPa)"
            settlement_vs_depth[settlement_col] = (
                base_disp_depth.iloc[:, 1].astype(float).to_numpy() * load_factor
            )
            stress_vs_depth[stress_col] = (
                base_stress_depth.iloc[:, 1].astype(float).to_numpy() * load_factor
            )

        result["depth_data_all_loads"] = settlement_vs_depth
        result["stress_depth_all_loads"] = stress_vs_depth
    else:
        result["depth_data_all_loads"] = pd.DataFrame({
            "Depth below ground (m)": result["depth_table"].iloc[:, 0].astype(float),
            "Settlement (mm)": np.zeros(len(result["depth_table"]))
        })
        result["stress_depth_all_loads"] = pd.DataFrame({
            "Depth below ground (m)": result["stress_table"].iloc[:, 0].astype(float),
            "Stress increment (kPa)": np.zeros(len(result["stress_table"]))
        })
    return result

def run_pile(P, mode, Dpile, Lpile, Ep, gamma_pile, pile_type,
             WT, E_values, phi_values, c_values, fos, permissible_movement):
    """3D elastic soil continuum with an axial pile and internally-assumed interface parameters."""
    if Lpile <= 0 or Lpile >= 45:
        raise ValueError("Pile length must be greater than 0 and less than 45 m.")
    if Dpile <= 0:
        raise ValueError("Pile diameter must be positive.")

    area = math.pi*Dpile**2/4.0
    perimeter = math.pi*Dpile

    # Internal preliminary interface assumptions (not user inputs):
    # IS 2911 (Part 1/Sec 2):2010 Annex B permits delta_i = phi_i and gives
    # shaft friction in the form K_i * sigma'_v * tan(delta_i).
    # For driven piles, K=1.0 is the lower end of the IS 2911 range (1 to 1.5)
    # for loose-to-dense sand with phi about 30 to 40 degrees.
    # For bored piles, use K=Ka=1-sin(phi) as a preliminary nondisplacement-pile
    # assumption. K remains site/construction dependent and should be calibrated.
    alpha_clay = 1.0
    # A local 3D domain is sufficient for the axial single-pile model;
    # using 2*Lpile as the radius created a needlessly large mesh.
    half = max(8.0*Dpile, 6.0)
    x,y,depths = make_grid(half,Dpile,pile=True,pile_length=Lpile)
    node,elem_map = build_soil_mesh(x,y,depths,E_values)
    nx,ny,nz = len(x),len(y),len(depths)
    i0=int(np.argmin(np.abs(x))); j0=int(np.argmin(np.abs(y)))

    # Separate pile nodes occupy the same coordinates as the soil centreline nodes.
    # Distributed zeroLength t-z springs transfer axial load between pile and continuum.
    pile_levels = sorted(set(list(np.arange(0.0,Lpile,1.0))+[float(Lpile)]))
    pile_tags = {}
    next_node = int(np.max(node))+1
    for dep in pile_levels:
        k=int(np.argmin(np.abs(depths-dep)))
        tag=int(next_node); next_node+=1
        pile_tags[float(dep)]=tag
        ops.node(tag,0.0,0.0,-float(dep))
        # Axial-only pile model: restrain lateral translations to avoid
        # zero-stiffness horizontal DOFs in the 3D truss elements.
        ops.fix(tag, 1, 1, 0)

    pile_mat=100
    ops.uniaxialMaterial("Elastic",int(pile_mat),30000000.0 if Ep is None else float(Ep))
    truss_tags=[]
    next_ele=max(elem_map.values())+1
    for a,b in zip(pile_levels[:-1],pile_levels[1:]):
        et=int(next_ele); next_ele+=1
        ops.element("truss",int(et),int(pile_tags[float(a)]),int(pile_tags[float(b)]),float(area),int(pile_mat))
        truss_tags.append((0.5*(a+b),int(et)))

    shaft_capacity=0.0
    spring_rows=[]
    spring_ele_tags=[]
    spring_mat=200
    spring_ele=next_ele
    for idx,dep in enumerate(pile_levels):
        if dep <= 1e-8:
            continue
        left = pile_levels[idx]-pile_levels[idx-1]
        right = pile_levels[idx+1]-pile_levels[idx] if idx < len(pile_levels)-1 else left
        tributary=0.5*(left+right)
        li=layer_index(dep)
        sig_eff=sigma_v_effective(dep,WT)
        phi_layer = float(phi_values[li])
        delta=math.radians(phi_layer)
        if pile_type == "Driven":
            K_i = 1.0
        else:
            K_i = max(1.0 - math.sin(delta), 0.0)
        tau=max(float(alpha_clay)*float(c_values[li]),0.0)+K_i*sig_eff*math.tan(delta)
        qult=max(tau*perimeter*tributary,0.01)
        G=float(E_values[li])/(2.0*(1.0+NU[li]))
        kspring=max(G*perimeter*tributary/max(0.1*Dpile,0.05),1.0)
        mat=int(spring_mat); spring_mat+=1
        # Elastic transfer spring for stable FEM displacement/stress analysis.
        # Ultimate shaft resistance remains calculated independently as qult.
        ops.uniaxialMaterial("Elastic",mat,float(kspring))
        soil_k=int(np.argmin(np.abs(depths-dep)))
        soil_nd=int(node[i0,j0,soil_k])
        pile_nd=int(pile_tags[float(dep)])
        ops.element("zeroLength",int(spring_ele),pile_nd,soil_nd,"-mat",mat,"-dir",3)
        spring_ele_tags.append(int(spring_ele)); spring_ele+=1
        shaft_capacity+=qult
        spring_rows.append({"Depth (m)":dep,"Layer":LAYER_NAMES[li],"Effective overburden (kPa)":sig_eff,
                            "K internal":K_i,"delta (degrees)":phi_layer,
                            "Shaft resistance contribution (kN)":qult,"Tributary length (m)":tributary})

    # Toe resistance spring is used for compression only; it is not counted in uplift resistance.
    toe_capacity=0.0
    if mode == "Compression":
        li=layer_index(Lpile)
        phi=math.radians(float(phi_values[li]))
        sig_tip=sigma_v_effective(Lpile,WT)
        nq=math.exp(math.pi*math.tan(phi))*(math.tan(math.pi/4.0+phi/2.0)**2)
        nc=(nq-1.0)/max(math.tan(phi),1e-6)
        qb=max(float(c_values[li]),0.0)*nc+sig_tip*nq
        toe_capacity=max(qb*area,0.01)
        Gtoe=float(E_values[li])/(2.0*(1.0+NU[li]))
        ktoe=max(float(E_values[li])*math.sqrt(area),1.0)
        mat=int(spring_mat)
        # Elastic toe spring; ultimate toe resistance is retained separately.
        ops.uniaxialMaterial("Elastic",mat,float(ktoe))
        ktip=int(np.argmin(np.abs(depths-Lpile)))
        soil_toe=int(node[i0,j0,ktip])
        pile_toe=int(pile_tags[float(Lpile)])
        ops.element("zeroLength",int(spring_ele),pile_toe,soil_toe,"-mat",mat,"-dir",3)

    # Concrete pile self-weight, reduced by buoyancy below the water table.
    ops.timeSeries("Linear",1)
    ops.pattern("Plain",1,1)
    # External axial load: compression is downward (negative global z); uplift is upward.
    external = -float(P) if mode == "Compression" else float(P)
    # Single-pile model: no pile cap is included. Applied axial load is applied at pile head.
    ops.load(int(pile_tags[0.0]),0.0,0.0,external)
    pile_weight_effective=0.0
    for a,b in zip(pile_levels[:-1],pile_levels[1:]):
        dz=b-a; mid=0.5*(a+b)
        gamma_eff=float(gamma_pile) if mid <= WT else max(float(gamma_pile)-GAMMA_W,0.0)
        w=gamma_eff*area*dz
        pile_weight_effective+=w
        ops.load(int(pile_tags[float(a)]),0.0,0.0,-w/2.0)
        ops.load(int(pile_tags[float(b)]),0.0,0.0,-w/2.0)

    solve_static_pile(10)
    # Report displacement as a positive magnitude for either loading direction.
    head_disp=abs(float(ops.nodeDisp(int(pile_tags[0.0]))[2]))*1000.0
    pile_disps=[]
    for dep in pile_levels:
        uz=float(ops.nodeDisp(int(pile_tags[float(dep)]))[2])
        pile_disps.append(abs(uz)*1000.0)
    axial_forces=[]
    for dep,et in truss_tags:
        resp=ops.eleResponse(int(et),"axialForce")
        force=float(np.asarray(resp,dtype=float).reshape(-1)[0]) if resp is not None and len(resp)>0 else float("nan")
        axial_forces.append(force)

    xc,dc,stress=vertical_stress_slice(x,y,depths,elem_map,j0)
    soil_disp = vertical_displacement_slice(x, y, depths, node, j0)
    fig1,ax1=plt.subplots(figsize=(8.2,5.0))
    cf=ax1.contourf(xc,dc,stress,levels=22,cmap="viridis")
    ax1.plot([0,0],[0,Lpile],"w--",lw=2,label="Pile axis")
    ax1.invert_yaxis(); ax1.set_xlabel("X (m)"); ax1.set_ylabel("Depth below ground (m)")
    ax1.set_title("Pile-induced vertical stress increment")
    ax1.legend(loc="upper right"); fig1.colorbar(cf,ax=ax1,label="Compressive stress increment (kPa)"); fig1.tight_layout()

    fig2,ax2=plt.subplots(figsize=(8.2,5.0))
    cf2=ax2.contourf(x,depths,soil_disp,levels=22,cmap="viridis")
    ax2.invert_yaxis(); ax2.set_xlabel("X (m)"); ax2.set_ylabel("Depth below ground (m)")
    ax2.set_title("Soil vertical-displacement distribution")
    fig2.colorbar(cf2,ax=ax2,label="Downward displacement (mm)"); fig2.tight_layout()

    fig3,ax3=plt.subplots(figsize=(5,6))
    ax3.plot(axial_forces,[d for d,_ in truss_tags],"o-"); ax3.invert_yaxis(); ax3.grid(True)
    ax3.set_xlabel("Pile axial force (kN)"); ax3.set_ylabel("Depth (m)")
    ax3.set_title("Pile axial force with depth"); fig3.tight_layout()

    # Ultimate resistance and allowable load are evaluated according to loading direction.
    # Uplift: Q_u = Q_s; Q_allow = Q_s/FOS + W_p.
    # Compression: Q_u = Q_s + Q_b; pile self-weight is a downward action,
    # therefore Q_allow at the pile head = Q_u/FOS - W_p.
    if mode == "Uplift":
        Qu = shaft_capacity
        allowable = shaft_capacity/max(float(fos), 1.0) + pile_weight_effective
        capacity_equation = "Q_allow = Q_s/FOS + W_p"
    else:
        Qu = shaft_capacity + toe_capacity
        allowable = max(Qu/max(float(fos), 1.0) - pile_weight_effective, 0.0)
        capacity_equation = "Q_allow = Q_u/FOS - W_p"

    demand = abs(float(P))
    capacity_ok = demand <= allowable
    settlement_ok = head_disp <= float(permissible_movement)
    disp_table = pd.DataFrame({
        "Depth (m)": pile_levels,
        "Pile axial displacement magnitude (mm)": pile_disps
    })

    # Export 21 proportional load levels up to the permissible pile-head movement.
    # The present pile FEM is linear elastic, so these intermediate values are
    # scaled from the applied-load solution rather than obtained from 21 new solves.
    applied_load = abs(float(P))
    permissible_value = float(permissible_movement)
    current_head_movement = abs(float(head_disp))
    if applied_load > 0.0 and current_head_movement > 1e-12:
        load_at_limit = applied_load * permissible_value / current_head_movement
        export_loads = np.linspace(0.0, load_at_limit, 21)
        load_rows = []
        movement_vs_depth = pd.DataFrame({
            "Depth below ground (m)": disp_table["Depth (m)"].astype(float)
        })
        base_pile_movement = disp_table["Pile axial displacement magnitude (mm)"].astype(float).to_numpy()
        for load_i in export_loads:
            factor = float(load_i) / applied_load
            load_rows.append({
                "Load (kN)": float(load_i),
                "Pile-head movement (mm)": current_head_movement * factor
            })
            movement_vs_depth[f"{load_i:.2f} kN | Pile movement (mm)"] = base_pile_movement * factor
        load_settlement_table = pd.DataFrame(load_rows)
    else:
        load_at_limit = float("nan")
        load_settlement_table = pd.DataFrame([
            {"Load (kN)": 0.0, "Pile-head movement (mm)": 0.0},
            {"Load (kN)": applied_load, "Pile-head movement (mm)": current_head_movement},
        ])
        movement_vs_depth = pd.DataFrame({
            "Depth below ground (m)": disp_table["Depth (m)"].astype(float),
            "Pile movement (mm)": np.zeros(len(disp_table)),
        })

    stress_table = pd.DataFrame(stress, columns=[f"X={v:.4f} m" for v in xc])
    stress_table.insert(0, "Element midpoint depth (m)", dc)
    soil_disp_table = pd.DataFrame(soil_disp, columns=[f"X={v:.4f} m" for v in x])
    soil_disp_table.insert(0, "Depth below ground (m)", depths)

    return {
        "mode": mode, "P": P, "D": Dpile, "L": Lpile,
        "head_disp": head_disp,
        "Qu": Qu, "Qs": shaft_capacity, "Qb": toe_capacity,
        "pile_weight": pile_weight_effective,
        "allowable": allowable, "demand": demand,
        "capacity_ok": capacity_ok,
        "permissible_movement": float(permissible_movement),
        "settlement_ok": settlement_ok,
        "capacity_equation": capacity_equation,
        "elements": len(elem_map), "figs": [fig1, fig2],
        "disp_table": disp_table,
        "load_settlement_table": load_settlement_table,
        "depth_data_all_loads": movement_vs_depth,
        "load_at_permissible_movement": load_at_limit,
        "stress_table": stress_table,
        "soil_disp_table": soil_disp_table,
        "pile_type": pile_type,
        "K_rule": "Driven: K=1.0; bored: K=1-sin(phi)",
        "delta_rule": "delta = phi",
        "alpha_internal": alpha_clay,
    }


# -------------------------- USER INTERFACE --------------------------
st.title("Foundation FEM Analysis")
st.caption("3D OpenSeesPy soil-continuum model | Separate shear-capacity and settlement checks")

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

    # Make the chosen soil properties available to all analysis functions.
    NU = nu_values
    GAMMA_BULK = gamma_bulk_values
    GAMMA_SAT = gamma_sat_values

    WT = st.number_input("Groundwater-table depth below ground (m)", value=3.0, min_value=0.0, max_value=45.0, step=0.5)
    st.divider()

    if foundation_type == "Shallow foundation":
        st.header("Footing inputs")
        P = st.number_input("Applied vertical load (kN)", value=750.0, min_value=1.0, step=50.0)
        B = st.number_input("Square footing width B (m)", value=2.2, min_value=0.5, max_value=8.0, step=0.1)
        Df = st.number_input("Foundation depth Df (m)", value=1.0, min_value=0.1, max_value=20.0, step=0.1)
        permissible_settlement = st.number_input("Permissible maximum settlement (mm)", value=50.0, min_value=1.0, max_value=200.0, step=1.0)
        bearing_fos = st.number_input("Bearing-capacity FOS", value=2.5, min_value=1.0, max_value=5.0, step=0.1)
        # Select the shear mechanism using the requested friction-angle threshold.
        base_layer_for_mode = layer_index(float(Df))
        failure_mode = "Local shear" if float(phi_values[base_layer_for_mode]) < 29.0 else "General shear"
        # IS 6403 depth factors are always applied internally; no interface input.
        run = st.button("Run shallow foundation FEM", type="primary", use_container_width=True)
    else:
        st.header("Pile inputs")
        load_mode = st.selectbox("Axial load condition", ["Compression", "Uplift"])
        P = st.number_input("Applied axial load (kN)", value=2000.0, min_value=1.0, step=100.0)
        pile_type = st.selectbox("Pile installation type", ["Bored cast-in-situ", "Driven"])
        Dpile = st.number_input("Pile diameter (m)", value=0.60, min_value=0.20, max_value=2.0, step=0.05)
        Lpile = st.number_input("Pile embedded length (m)", value=24.0, min_value=2.0, max_value=44.0, step=1.0)
        Ep = st.number_input("Pile Young's modulus Ep (kPa)", value=30000000.0, min_value=100000.0, step=1000000.0)
        gamma_pile = st.number_input("Pile unit weight (kN/m3)", value=25.0, min_value=15.0, max_value=30.0, step=0.5)
        permissible_movement = st.number_input(
            "Permissible pile-head movement (mm)", value=25.0,
            min_value=1.0, max_value=200.0, step=1.0
        )
        fos = st.number_input("Pile capacity FOS", value=3.0, min_value=2.5, max_value=5.0, step=0.1)
        run = st.button("Run pile FEM", type="primary", use_container_width=True)


if run:
    try:
        with st.spinner("Building the 3D soil mesh and solving with OpenSeesPy..."):
            if foundation_type == "Shallow foundation":
                result = run_shallow_with_limit(
                    P, B, Df, WT, E_values, phi_values, c_values,
                    bearing_fos, permissible_settlement, failure_mode
                )
            else:
                result = run_pile(
                    P, load_mode, Dpile, Lpile, Ep, gamma_pile, pile_type,
                    WT, E_values, phi_values, c_values, fos, permissible_movement
                )
            st.session_state["result"] = result
            st.session_state["result_type"] = foundation_type
    except Exception as e:
        st.error(f"Analysis error: {e}")


if "result" in st.session_state and st.session_state.get("result_type") == foundation_type:
    r = st.session_state["result"]
    st.divider()
    if foundation_type == "Shallow foundation":
        bc = r["bearing"]
        st.subheader("Analysis summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Applied gross pressure", f"{r['pressure']:.2f} kPa")
        c2.metric("Net safe bearing pressure", f"{bc['q_safe_net']:.2f} kPa")
        c3.metric("Maximum settlement at applied load", f"{abs(r['max_set']):.2f} mm")
        c4, c5, c6 = st.columns(3)
        c4.metric("Shear-capacity check", "PASS" if bc["bearing_ok"] else "EXCEEDS", delta="Applied net pressure vs net safe capacity")
        c5.metric("Settlement check", "WITHIN LIMIT" if r["max_set"] <= r["permissible_settlement"] else "EXCEEDS LIMIT", delta=f"Limit = {r['permissible_settlement']:.1f} mm")
        c6.metric("Load at permissible settlement", f"{r['load_at_permissible_settlement']:.1f} kN" if np.isfinite(r["load_at_permissible_settlement"]) else "Check FEM displacement")
        st.caption(
            f"Net applied pressure = {bc['q_applied_net']:.2f} kPa | "
            f"Net safe bearing pressure = {bc['q_safe_net']:.2f} kPa | "
            f"Gross pressure at settlement limit = {r['pressure_at_permissible_settlement']:.2f} kPa"
            if np.isfinite(r["pressure_at_permissible_settlement"]) else "Settlement-limit load could not be estimated."
        )

        st.subheader("3D FEM distribution — vertical section through footing centre")
        left, right = st.columns(2)
        with left:
            st.pyplot(r["figs"][0], use_container_width=True)
        with right:
            st.pyplot(r["figs"][1], use_container_width=True)

        # One Excel workbook with only the requested load-settlement and
        # settlement-with-depth results.
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            r["load_settlement_table"].to_excel(
                writer, sheet_name="Load_Settlement", index=False
            )
            r["depth_data_all_loads"].to_excel(
                writer, sheet_name="Settlement_vs_Depth", index=False
            )

            for worksheet in writer.book.worksheets:
                worksheet.freeze_panes = "B2"
                worksheet.auto_filter.ref = worksheet.dimensions
                for column_cells in worksheet.columns:
                    max_length = max(
                        (len(str(cell.value)) if cell.value is not None else 0)
                        for cell in column_cells
                    )
                    worksheet.column_dimensions[column_cells[0].column_letter].width = min(
                        max(max_length + 2, 14), 34
                    )

        st.download_button(
            "Download Excel results",
            data=buffer.getvalue(),
            file_name="Shallow_Foundation_Load_Settlement_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )
        base_layer = layer_index(float(Df))
        influence_bottom = Df + B
        if any(Df < boundary < influence_bottom for boundary in LAYER_BOUNDS[1:-1]):
            st.warning("The footing influence zone crosses a soil-layer boundary. The displayed IS 6403 check uses the layer at footing-base level; verify the layered profile separately before design.")
        st.info("Settlement is reported as a positive downward magnitude. The shear mechanism is selected internally: local shear when the footing-base friction angle is below 29 degrees, otherwise general shear. IS 6403 bearing factors and depth factors are applied automatically; their numerical values are included in the exported calculation summary. The soil FEM is linear elastic; the settlement-limit load and intermediate load-depth data are proportional estimates from the applied-load FEM solution, not repeated nonlinear FEM runs.")

    else:
        st.subheader("Pile analysis summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Ultimate capacity, Qᵤ", f"{r['Qu']:.1f} kN")
        c2.metric("Allowable capacity, Qₐₗₗₒw", f"{r['allowable']:.1f} kN")
        movement_name = "Pile-head settlement" if r["mode"] == "Compression" else "Pile-head uplift movement"
        c3.metric(movement_name, f"{r['head_disp']:.2f} mm")

        c4, c5 = st.columns(2)
        c4.metric("Capacity check", "PASS" if r["capacity_ok"] else "EXCEEDS",
                  delta=f"Applied load = {r['demand']:.1f} kN")
        c5.metric("Settlement check", "WITHIN LIMIT" if r["settlement_ok"] else "EXCEEDS LIMIT",
                  delta=f"Permissible movement = {r['permissible_movement']:.1f} mm")

        st.caption(r["capacity_equation"] +
                   f" | FOS = {fos:.2f} | Effective pile self-weight Wₚ = {r['pile_weight']:.1f} kN")
        st.subheader("3D FEM distribution")
        left, right = st.columns(2)
        with left:
            st.pyplot(r["figs"][0], use_container_width=True)
        with right:
            st.pyplot(r["figs"][1], use_container_width=True)

        # Pile workbook uses the same two output sheets as the shallow workbook.
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            r["load_settlement_table"].to_excel(
                writer, sheet_name="Load_Settlement", index=False
            )
            r["depth_data_all_loads"].to_excel(
                writer, sheet_name="Settlement_vs_Depth", index=False
            )

            for worksheet in writer.book.worksheets:
                worksheet.freeze_panes = "B2"
                worksheet.auto_filter.ref = worksheet.dimensions
                for column_cells in worksheet.columns:
                    max_length = max(
                        (len(str(cell.value)) if cell.value is not None else 0)
                        for cell in column_cells
                    )
                    worksheet.column_dimensions[column_cells[0].column_letter].width = min(
                        max(max_length + 2, 14), 34
                    )

        st.download_button(
            "Download Excel results",
            data=buffer.getvalue(),
            file_name="Pile_Foundation_Load_Settlement_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )
        st.info(
            "Single-pile analysis only; no pile cap or pile-group contribution. The pile–soil "
            "interface parameters are calculated internally from pile type and soil friction angle "
            "(δ = φ); they are "
            "not user inputs. The 3D elastic soil continuum and elastic axial transfer springs "
            "provide the displacement/stress estimate; ultimate capacity is checked separately. "
            "Use site-specific pile-load-test or geotechnical design parameters for final design."
        )
else:
    st.info("Select the foundation type, enter the soil/foundation properties in the sidebar, and run the analysis.")
