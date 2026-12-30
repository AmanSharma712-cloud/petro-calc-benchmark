"""Parameterized problem generators across six petroleum engineering domains.

Each builder returns a plain dictionary containing:
- domain, family, difficulty
- prompt (natural engineering wording)
- answer (float), unit (str), rel_tol (float), abs_tol (float)
- traps (list of {label, value} representing common engineering mistakes)
- inputs (dict of numeric parameters used to build the question)
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

from petrocalc import solvers
from petrocalc.conversions import (
    ACRE_TO_SQFT,
    CUFT_PER_BBL,
    HYDROSTATIC_CONST,
    api_to_sg,
)

ProblemBuilder = Callable[[random.Random], dict[str, Any]]


def _trap(label: str, value: float, digits: int = 4) -> dict[str, Any]:
    return {"label": label, "value": round(float(value), digits)}


def _item(
    domain: str,
    family: str,
    difficulty: str,
    prompt: str,
    answer: float,
    unit: str,
    inputs: dict[str, Any],
    traps: list[dict[str, Any]] | None = None,
    rel_tol: float = 0.02,
    abs_tol: float = 1e-3,
    digits: int = 4,
) -> dict[str, Any]:
    return {
        "domain": domain,
        "family": family,
        "difficulty": difficulty,
        "prompt": prompt.strip(),
        "answer": round(float(answer), digits),
        "unit": unit,
        "rel_tol": rel_tol,
        "abs_tol": abs_tol,
        "traps": traps or [],
        "inputs": inputs,
    }


# ---------------------------------------------------------------------------
# 1. Reservoir Engineering
# ---------------------------------------------------------------------------

def res_ooip(rng: random.Random) -> dict[str, Any]:
    area = rng.choice([160, 240, 320, 480, 640, 800])
    h_net = rng.randint(18, 65)
    h_gross = h_net + rng.randint(10, 35)
    phi_pct = rng.randint(14, 26)
    sw_pct = rng.randint(20, 38)
    bo = round(rng.uniform(1.12, 1.48), 2)
    ans = solvers.ooip_volumetric(area, h_net, phi_pct / 100, sw_pct / 100, bo) / 1e6
    trap_gross = solvers.ooip_volumetric(area, h_gross, phi_pct / 100, sw_pct / 100, bo) / 1e6
    trap_no_bo = ans * bo
    trap_sw = solvers.ooip_volumetric(area, h_net, phi_pct / 100, 1 - sw_pct / 100, bo) / 1e6
    prompt = (
        f"An oil reservoir covers {area} acres with a gross thickness of {h_gross} ft and "
        f"net pay of {h_net} ft. Average porosity is {phi_pct}%, initial water saturation is "
        f"{sw_pct}%, and the oil formation volume factor is {bo} rb/STB. "
        f"Estimate the original oil in place (OOIP) in MMSTB."
    )
    return _item(
        "reservoir", "ooip_volumetric", "medium", prompt, ans, "MMSTB",
        {"area_acres": area, "h_gross_ft": h_gross, "h_net_ft": h_net, "phi_pct": phi_pct, "sw_pct": sw_pct, "bo": bo},
        [_trap("used_gross_thickness", trap_gross), _trap("forgot_bo_division", trap_no_bo), _trap("used_sw_instead_of_so", trap_sw)],
        abs_tol=0.05,
    )


def res_ogip(rng: random.Random) -> dict[str, Any]:
    area = rng.choice([320, 480, 640, 960, 1280])
    h = rng.randint(25, 80)
    phi_pct = rng.randint(12, 24)
    sw_pct = rng.randint(18, 35)
    bg = round(rng.uniform(0.0038, 0.0072), 4)
    ans = solvers.ogip_volumetric(area, h, phi_pct / 100, sw_pct / 100, bg) / 1e9
    trap_used_7758 = (7758.0 * area * h * (phi_pct / 100) * (1 - sw_pct / 100) / bg) / 1e9
    trap_forgot_bg = (ACRE_TO_SQFT * area * h * (phi_pct / 100) * (1 - sw_pct / 100)) / 1e9
    prompt = (
        f"A dry-gas zone spans {area} acres with {h} ft of net pay, {phi_pct}% porosity, "
        f"and {sw_pct}% connate water saturation. Given a gas formation volume factor "
        f"Bg = {bg} rcf/scf, compute the original gas in place (OGIP) in Bscf."
    )
    return _item(
        "reservoir", "ogip_volumetric", "medium", prompt, ans, "Bscf",
        {"area_acres": area, "h_ft": h, "phi_pct": phi_pct, "sw_pct": sw_pct, "bg_rcf_scf": bg},
        [_trap("used_7758_instead_of_43560", trap_used_7758), _trap("forgot_bg_division", trap_forgot_bg)],
        abs_tol=0.1,
    )


def res_recovery_factor(rng: random.Random) -> dict[str, Any]:
    ooip = round(rng.uniform(18.0, 95.0), 1)
    rf_target = rng.uniform(16.0, 44.0)
    np_mmstb = round(ooip * rf_target / 100.0, 2)
    water_prod = round(rng.uniform(2.5, 18.0), 1)
    ans = solvers.recovery_factor_pct(np_mmstb, ooip)
    trap_total_liq = ((np_mmstb + water_prod) / ooip) * 100.0
    prompt = (
        f"A mature field originally held {ooip} MMSTB of oil in place. To date it has "
        f"produced {np_mmstb} MMSTB of oil and {water_prod} MMbbl of water. "
        f"Calculate the current oil recovery factor in percent (%)."
    )
    return _item(
        "reservoir", "recovery_factor_pct", "easy", prompt, ans, "%",
        {"ooip_mmstb": ooip, "cum_oil_mmstb": np_mmstb, "cum_water_mmbbl": water_prod},
        [_trap("included_water_in_oil_recovery", trap_total_liq), _trap("fraction_not_percent", ans / 100.0)],
        abs_tol=0.1,
    )


def res_darcy_oil(rng: random.Random) -> dict[str, Any]:
    k = rng.choice([25, 45, 70, 110, 150, 220])
    h = rng.randint(20, 60)
    pe = rng.randint(2800, 4200)
    pwf = pe - rng.randint(450, 1200)
    mu = round(rng.uniform(0.7, 2.4), 2)
    bo = round(rng.uniform(1.15, 1.38), 2)
    re = rng.choice([660, 1000, 1320, 1500])
    rw = rng.choice([0.25, 0.33, 0.35, 0.42])
    skin = round(rng.choice([-1.5, 0.0, 2.5, 4.0, 6.0]), 1)
    ans = solvers.darcy_radial_oil_rate(k, h, pe, pwf, mu, bo, re, rw, skin)
    trap_no_skin = solvers.darcy_radial_oil_rate(k, h, pe, pwf, mu, bo, re, rw, 0.0)
    trap_log10 = ans * (math.log(re / rw) + skin) / (math.log10(re / rw) + skin)
    prompt = (
        f"For steady-state radial oil flow, a reservoir has permeability k = {k} md, "
        f"net pay h = {h} ft, boundary pressure pe = {pe} psi, flowing BHP pwf = {pwf} psi, "
        f"oil viscosity = {mu} cp, Bo = {bo} rb/STB, drainage radius re = {re} ft, "
        f"wellbore radius rw = {rw} ft, and skin factor s = {skin}. "
        f"Find the oil production rate in STB/d."
    )
    return _item(
        "reservoir", "darcy_radial_oil_rate", "hard", prompt, ans, "STB/d",
        {"k_md": k, "h_ft": h, "pe_psi": pe, "pwf_psi": pwf, "mu_cp": mu, "bo": bo, "re_ft": re, "rw_ft": rw, "skin": skin},
        [_trap("ignored_skin", trap_no_skin), _trap("used_log10_instead_of_ln", trap_log10)],
        abs_tol=1.0,
    )


def res_darcy_gas(rng: random.Random) -> dict[str, Any]:
    k = rng.choice([4, 8, 15, 25, 40])
    h = rng.randint(20, 55)
    pe = rng.randint(2600, 4400)
    pwf = pe - rng.randint(500, 1400)
    mu_g = round(rng.uniform(0.016, 0.028), 3)
    z = round(rng.uniform(0.84, 0.96), 2)
    temp_f = rng.randint(140, 230)
    re = rng.choice([1000, 1320, 1500, 2000])
    rw = rng.choice([0.25, 0.33, 0.35])
    skin = round(rng.choice([0.0, 1.5, 3.0]), 1)
    ans = solvers.darcy_radial_gas_rate(k, h, pe, pwf, mu_g, z, temp_f, re, rw, skin)
    trap_temp_f = ans * (temp_f + 459.67) / temp_f
    trap_no_075 = solvers.darcy_radial_gas_rate(k, h, pe, pwf, mu_g, z, temp_f, re, rw, skin + 0.75)
    prompt = (
        f"Estimate the pseudo-steady-state dry gas flow rate (in Mscf/d) using the pressure-squared "
        f"radial Darcy equation: qg = k·h·(pe² - pwf²) / [1424·μg·Z·T·(ln(re/rw) - 0.75 + s)]. "
        f"Given k = {k} md, h = {h} ft, pe = {pe} psia, pwf = {pwf} psia, μg = {mu_g} cp, "
        f"Z = {z}, reservoir temperature T = {temp_f} °F, re = {re} ft, rw = {rw} ft, and skin s = {skin}."
    )
    return _item(
        "reservoir", "darcy_radial_gas_rate", "hard", prompt, ans, "Mscf/d",
        {"k_md": k, "h_ft": h, "pe_psi": pe, "pwf_psi": pwf, "mu_g_cp": mu_g, "z": z, "temp_f": temp_f, "re_ft": re, "rw_ft": rw, "skin": skin},
        [_trap("used_fahrenheit_instead_of_rankine", trap_temp_f), _trap("omitted_0.75_term", trap_no_075)],
        abs_tol=5.0,
    )


def res_total_compressibility(rng: random.Random) -> dict[str, Any]:
    sw = round(rng.uniform(0.20, 0.35), 2)
    sg = round(rng.uniform(0.05, 0.20), 2)
    so = round(1.0 - sw - sg, 2)
    co = round(rng.uniform(9.0, 22.0), 1)
    cw = round(rng.uniform(2.5, 4.0), 1)
    cg = round(rng.uniform(80.0, 260.0), 1)
    cf = round(rng.uniform(3.0, 6.0), 1)
    ans = solvers.total_compressibility(so, co, sw, cw, sg, cg, cf)
    trap_no_cf = ans - cf
    prompt = (
        f"Calculate the total system compressibility ct in units of 10^-6 psi^-1 (micropsi^-1) "
        f"for a reservoir with saturations So = {so}, Sw = {sw}, and Sg = {sg}. "
        f"Compressibilities (in 10^-6 psi^-1) are co = {co}, cw = {cw}, cg = {cg}, and "
        f"formation (rock) compressibility cf = {cf}."
    )
    return _item(
        "reservoir", "total_compressibility", "easy", prompt, ans, "1e-6/psi",
        {"so": so, "sw": sw, "sg": sg, "co": co, "cw": cw, "cg": cg, "cf": cf},
        [_trap("forgot_rock_compressibility", trap_no_cf)],
        abs_tol=0.1,
    )


# ---------------------------------------------------------------------------
# 2. Petrophysics
# ---------------------------------------------------------------------------

def pet_density_porosity(rng: random.Random) -> dict[str, Any]:
    rho_ma, lith = rng.choice([(2.65, "sandstone"), (2.71, "limestone"), (2.87, "dolomite")])
    rho_f = rng.choice([1.0, 1.05, 1.1])
    target_phi = rng.uniform(0.10, 0.28)
    rho_b = round(rho_ma - target_phi * (rho_ma - rho_f), 3)
    ans = solvers.density_porosity(rho_ma, rho_b, rho_f) * 100.0
    prompt = (
        f"A density log in a clean {lith} formation (matrix density {rho_ma} g/cm³) reads "
        f"a bulk density of {rho_b} g/cm³. Assuming fluid density is {rho_f} g/cm³, "
        f"calculate the density porosity in percent (%)."
    )
    return _item(
        "petrophysics", "density_porosity", "easy", prompt, ans, "%",
        {"lithology": lith, "rho_ma": rho_ma, "rho_b": rho_b, "rho_f": rho_f},
        [_trap("fraction_not_percent", ans / 100.0)],
        abs_tol=0.15,
    )


def pet_sonic_porosity(rng: random.Random) -> dict[str, Any]:
    dt_ma, lith = rng.choice([(55.5, "sandstone"), (47.6, "limestone"), (43.5, "dolomite")])
    dt_f = rng.choice([185.0, 189.0])
    target_phi = rng.uniform(0.09, 0.26)
    dt_log = round(dt_ma + target_phi * (dt_f - dt_ma), 1)
    ans = solvers.wyllie_sonic_porosity(dt_log, dt_ma, dt_f) * 100.0
    prompt = (
        f"Using the Wyllie time-average equation for a {lith} interval with "
        f"matrix transit time Δtma = {dt_ma} μs/ft, fluid transit time Δtf = {dt_f} μs/ft, "
        f"and measured sonic transit time Δtlog = {dt_log} μs/ft, compute the sonic porosity in percent (%)."
    )
    return _item(
        "petrophysics", "wyllie_sonic_porosity", "easy", prompt, ans, "%",
        {"lithology": lith, "dt_ma": dt_ma, "dt_f": dt_f, "dt_log": dt_log},
        [_trap("fraction_not_percent", ans / 100.0)],
        abs_tol=0.15,
    )


def pet_nd_porosity(rng: random.Random) -> dict[str, Any]:
    phi_n = round(rng.uniform(8.0, 20.0), 1)
    phi_d = round(rng.uniform(16.0, 32.0), 1)
    ans = solvers.neutron_density_porosity(phi_n, phi_d)
    trap_avg = 0.5 * (phi_n + phi_d)
    prompt = (
        f"In a gas-bearing sandstone interval, the neutron porosity is {phi_n}% and "
        f"the density porosity is {phi_d}%. Estimate the effective porosity using the "
        f"root-mean-square neutron-density combination formula in percent (%)."
    )
    return _item(
        "petrophysics", "neutron_density_porosity", "medium", prompt, ans, "%",
        {"phi_n_pct": phi_n, "phi_d_pct": phi_d},
        [_trap("used_arithmetic_mean", trap_avg)],
        abs_tol=0.15,
    )


def pet_archie_sw(rng: random.Random) -> dict[str, Any]:
    a = rng.choice([0.62, 0.81, 1.0])
    m = rng.choice([1.8, 2.0, 2.15])
    n = 2.0
    rw = round(rng.uniform(0.03, 0.14), 3)
    phi = round(rng.uniform(0.14, 0.28), 3)
    rt = round(rng.uniform(8.0, 65.0), 1)
    ans = solvers.archie_water_saturation(a, rw, phi, rt, m, n) * 100.0
    ans = min(ans, 100.0)
    if ans >= 99.0 or ans < 12.0:
        rt = round((a * rw) / ((phi**m) * (0.34**n)), 1)
        ans = solvers.archie_water_saturation(a, rw, phi, rt, m, n) * 100.0
    trap_no_sqrt = ((a * rw) / ((phi**m) * rt)) * 100.0
    prompt = (
        f"Using Archie's equation with tortuosity factor a = {a}, cementation exponent m = {m}, "
        f"saturation exponent n = {n}, formation water resistivity Rw = {rw} ohm·m, "
        f"porosity φ = {phi} (fraction), and true formation resistivity Rt = {rt} ohm·m, "
        f"calculate the water saturation Sw in percent (%)."
    )
    return _item(
        "petrophysics", "archie_water_saturation", "medium", prompt, ans, "%",
        {"a": a, "m": m, "n": n, "rw": rw, "phi": phi, "rt": rt},
        [_trap("forgot_nth_root", trap_no_sqrt), _trap("fraction_not_percent", ans / 100.0)],
        abs_tol=0.25,
    )


def pet_larionov_vsh(rng: random.Random) -> dict[str, Any]:
    gr_clean = rng.randint(15, 32)
    gr_shale = rng.randint(105, 145)
    gr_val = rng.randint(gr_clean + 18, gr_shale - 22)
    igr = (gr_val - gr_clean) / (gr_shale - gr_clean)
    ans = solvers.larionov_tertiary_vsh(gr_val, gr_clean, gr_shale) * 100.0
    prompt = (
        f"A Tertiary sandstone zone shows a gamma ray reading of {gr_val} API. "
        f"The clean sand baseline is {gr_clean} API and the shale baseline is {gr_shale} API. "
        f"Using the Larionov Tertiary correlation, Vsh = 0.083 * (2^(3.7 * IGR) - 1), "
        f"compute the shale volume Vsh in percent (%)."
    )
    return _item(
        "petrophysics", "larionov_tertiary_vsh", "hard", prompt, ans, "%",
        {"gr": gr_val, "gr_clean": gr_clean, "gr_shale": gr_shale},
        [_trap("returned_linear_igr", igr * 100.0), _trap("fraction_not_percent", ans / 100.0)],
        abs_tol=0.25,
    )


def pet_hcpv(rng: random.Random) -> dict[str, Any]:
    h_gross = rng.randint(55, 130)
    ntg = round(rng.uniform(0.45, 0.85), 2)
    h_net = round(h_gross * ntg, 1)
    phi_pct = rng.randint(14, 27)
    sw_pct = rng.randint(20, 42)
    ans = solvers.hydrocarbon_pore_volume_ft(h_net, phi_pct / 100, sw_pct / 100)
    trap_gross = solvers.hydrocarbon_pore_volume_ft(h_gross, phi_pct / 100, sw_pct / 100)
    prompt = (
        f"A reservoir interval has a gross thickness of {h_gross} ft, net-to-gross ratio of {ntg}, "
        f"average porosity of {phi_pct}%, and water saturation of {sw_pct}%. "
        f"Compute the hydrocarbon pore thickness (h_net * φ * (1 - Sw)) in ft."
    )
    return _item(
        "petrophysics", "hydrocarbon_pore_volume_ft", "medium", prompt, ans, "ft",
        {"h_gross_ft": h_gross, "ntg": ntg, "h_net_ft": h_net, "phi_pct": phi_pct, "sw_pct": sw_pct},
        [_trap("used_gross_thickness", trap_gross)],
        abs_tol=0.05,
    )


# ---------------------------------------------------------------------------
# 3. Drilling Engineering
# ---------------------------------------------------------------------------

def drl_hydrostatic(rng: random.Random) -> dict[str, Any]:
    tvd = rng.randint(7200, 13500)
    md = tvd + rng.randint(800, 3200)
    mw = round(rng.uniform(8.9, 14.8), 1)
    ans = solvers.hydrostatic_pressure(mw, tvd)
    trap_md = solvers.hydrostatic_pressure(mw, md)
    prompt = (
        f"A directional well is drilled to a measured depth (MD) of {md:,} ft and a "
        f"true vertical depth (TVD) of {tvd:,} ft. With pumps off, the hole contains "
        f"{mw} ppg drilling mud. What is the bottomhole hydrostatic pressure in psi?"
    )
    return _item(
        "drilling", "hydrostatic_pressure", "easy", prompt, ans, "psi",
        {"md_ft": md, "tvd_ft": tvd, "mud_weight_ppg": mw},
        [_trap("used_md_instead_of_tvd", trap_md)],
        abs_tol=1.0,
    )


def drl_ecd(rng: random.Random) -> dict[str, Any]:
    tvd = rng.randint(8000, 14000)
    md = tvd + rng.randint(700, 2600)
    mw = round(rng.uniform(9.4, 15.2), 1)
    apl = rng.randint(180, 540)
    ans = solvers.ecd_ppg(mw, apl, tvd)
    trap_md = solvers.ecd_ppg(mw, apl, md)
    prompt = (
        f"While circulating {mw} ppg mud in a well with TVD = {tvd:,} ft and MD = {md:,} ft, "
        f"the annular friction pressure loss is {apl} psi. "
        f"Calculate the equivalent circulating density (ECD) in ppg."
    )
    return _item(
        "drilling", "ecd_ppg", "medium", prompt, ans, "ppg",
        {"tvd_ft": tvd, "md_ft": md, "mud_weight_ppg": mw, "annular_loss_psi": apl},
        [_trap("used_md_instead_of_tvd", trap_md)],
        abs_tol=0.05,
    )


def drl_kill_mw(rng: random.Random) -> dict[str, Any]:
    tvd = rng.randint(7500, 12800)
    mw = round(rng.uniform(9.2, 13.8), 1)
    sidpp = rng.randint(250, 720)
    sicp = sidpp + rng.randint(120, 350)
    ans = solvers.kill_mud_weight(mw, sidpp, tvd)
    trap_sicp = solvers.kill_mud_weight(mw, sicp, tvd)
    prompt = (
        f"After shutting in a well on a kick, SIDPP stabilizes at {sidpp} psi and "
        f"SICP stabilizes at {sicp} psi. Current mud weight is {mw} ppg and bit TVD is {tvd:,} ft. "
        f"Compute the required kill mud weight (KMW) in ppg."
    )
    return _item(
        "drilling", "kill_mud_weight", "medium", prompt, ans, "ppg",
        {"tvd_ft": tvd, "mud_weight_ppg": mw, "sidpp_psi": sidpp, "sicp_psi": sicp},
        [_trap("used_sicp_instead_of_sidpp", trap_sicp)],
        abs_tol=0.05,
    )


def drl_maasp(rng: random.Random) -> dict[str, Any]:
    shoe_tvd = rng.randint(4200, 8800)
    bit_tvd = shoe_tvd + rng.randint(1800, 4200)
    mw = round(rng.uniform(9.2, 12.2), 1)
    lot_emw = round(mw + rng.uniform(1.4, 3.6), 1)
    ans = solvers.maasp_psi(lot_emw, mw, shoe_tvd)
    trap_bit_tvd = solvers.maasp_psi(lot_emw, mw, bit_tvd)
    prompt = (
        f"Surface/intermediate casing is set at {shoe_tvd:,} ft TVD where a leak-off test "
        f"established a fracture gradient equivalent to {lot_emw} ppg. The bit is currently "
        f"drilling at {bit_tvd:,} ft TVD with {mw} ppg mud. "
        f"Calculate the maximum allowable annular surface pressure (MAASP) in psi."
    )
    return _item(
        "drilling", "maasp_psi", "medium", prompt, ans, "psi",
        {"shoe_tvd_ft": shoe_tvd, "bit_tvd_ft": bit_tvd, "mud_weight_ppg": mw, "frac_grad_ppg": lot_emw},
        [_trap("used_bit_tvd_instead_of_shoe_tvd", trap_bit_tvd)],
        abs_tol=1.0,
    )


def drl_annular_vel(rng: random.Random) -> dict[str, Any]:
    hole_in, pipe_in = rng.choice([(12.25, 5.0), (8.5, 5.0), (8.5, 4.5), (9.875, 5.0), (6.125, 3.5)])
    gpm = rng.choice([280, 340, 420, 480, 560, 620])
    ans = solvers.annular_velocity_fpm(gpm, hole_in, pipe_in)
    trap_pipe_sq = 24.51 * gpm / (hole_in**2)
    prompt = (
        f"Mud is circulated at {gpm} gpm through the annulus between a {hole_in}-in open hole "
        f"and {pipe_in}-in OD drill pipe. Calculate the average annular velocity in ft/min."
    )
    return _item(
        "drilling", "annular_velocity_fpm", "easy", prompt, ans, "ft/min",
        {"flow_gpm": gpm, "hole_in": hole_in, "pipe_od_in": pipe_in},
        [_trap("forgot_pipe_od", trap_pipe_sq)],
        abs_tol=0.5,
    )


def drl_bottoms_up(rng: random.Random) -> dict[str, Any]:
    hole_in, pipe_in = rng.choice([(12.25, 5.0), (8.5, 5.0), (8.5, 4.5), (6.125, 3.5)])
    tvd = rng.randint(6800, 11200)
    md = tvd + rng.randint(600, 2400)
    gpm = rng.choice([252, 336, 420, 504, 588])
    pump_bpm = gpm / 42.0
    ans = solvers.bottoms_up_minutes(hole_in, pipe_in, md, pump_bpm)
    trap_tvd = solvers.bottoms_up_minutes(hole_in, pipe_in, tvd, pump_bpm)
    prompt = (
        f"A deviated wellbore has MD = {md:,} ft and TVD = {tvd:,} ft. "
        f"The uniform annulus is formed by an {hole_in}-in hole and {pipe_in}-in OD drill pipe. "
        f"With pumps running at {gpm} gpm (1 bbl = 42 gal), calculate the bottoms-up "
        f"circulation time in minutes."
    )
    return _item(
        "drilling", "bottoms_up_minutes", "hard", prompt, ans, "min",
        {"md_ft": md, "tvd_ft": tvd, "hole_in": hole_in, "pipe_od_in": pipe_in, "flow_gpm": gpm},
        [_trap("used_tvd_instead_of_md", trap_tvd)],
        abs_tol=0.5,
    )


# ---------------------------------------------------------------------------
# 4. Production Engineering
# ---------------------------------------------------------------------------

def prd_pi(rng: random.Random) -> dict[str, Any]:
    pr = rng.randint(2600, 4400)
    pwf = pr - rng.randint(300, 1100)
    q = rng.randint(450, 2400)
    ans = solvers.productivity_index(q, pr, pwf)
    prompt = (
        f"An undersaturated oil well tests at {q:,} STB/d with a flowing bottomhole pressure "
        f"of {pwf:,} psi. The static reservoir pressure is {pr:,} psi. "
        f"Compute the linear productivity index J in STB/d/psi."
    )
    return _item(
        "production", "productivity_index", "easy", prompt, ans, "STB/d/psi",
        {"q_stb_d": q, "pr_psi": pr, "pwf_psi": pwf},
        [_trap("divided_by_pwf", q / pwf)],
        abs_tol=0.05,
    )


def prd_vogel(rng: random.Random) -> dict[str, Any]:
    pr = rng.randint(1800, 3200)
    q_max = rng.randint(900, 3200)
    pwf = rng.randint(int(0.25 * pr), int(0.8 * pr))
    ans = solvers.vogel_oil_rate(q_max, pr, pwf)
    trap_linear = q_max * (1.0 - pwf / pr)
    prompt = (
        f"A saturated oil reservoir follows Vogel's IPR curve with static pressure pr = {pr:,} psi "
        f"and absolute open-flow potential qmax = {q_max:,} STB/d. "
        f"Find the expected oil production rate at a flowing bottomhole pressure of {pwf:,} psi in STB/d."
    )
    return _item(
        "production", "vogel_oil_rate", "medium", prompt, ans, "STB/d",
        {"pr_psi": pr, "q_max": q_max, "pwf_psi": pwf},
        [_trap("assumed_linear_ipr", trap_linear)],
        abs_tol=2.0,
    )


def prd_fetkovich(rng: random.Random) -> dict[str, Any]:
    pr = rng.randint(2000, 3800)
    pwf = rng.randint(900, pr - 500)
    c_coeff = round(rng.uniform(0.015, 0.08), 4)
    n_exp = round(rng.choice([0.65, 0.72, 0.78, 0.85]), 2)
    ans = solvers.fetkovich_gas_rate(c_coeff, pr, pwf, n_exp)
    prompt = (
        f"A gas well obeys the Fetkovich deliverability equation qg = C·(pr² - pwf²)^n "
        f"with C = {c_coeff} Mscf/(d·psi^(2n)) and n = {n_exp}. "
        f"If pr = {pr:,} psia and pwf = {pwf:,} psia, compute the gas rate in Mscf/d."
    )
    return _item(
        "production", "fetkovich_gas_rate", "medium", prompt, ans, "Mscf/d",
        {"c_coeff": c_coeff, "pr_psi": pr, "pwf_psi": pwf, "n_exp": n_exp},
        [],
        abs_tol=2.0,
    )


def prd_gilbert_choke(rng: random.Random) -> dict[str, Any]:
    q = rng.randint(350, 1400)
    glr = rng.randint(400, 1800)
    choke = rng.choice([20, 24, 28, 32, 36, 40])
    ans = solvers.gilbert_choke_whp(q, glr, choke)
    prompt = (
        f"Using Gilbert's critical choke correlation pwh = 10·q·GLR^0.546 / S^1.89 "
        f"(where S is choke diameter in 64ths of an inch), estimate the required wellhead "
        f"pressure (in psi) for q = {q:,} STB/d, GLR = {glr:,} scf/bbl, and a {choke}/64-in choke."
    )
    return _item(
        "production", "gilbert_choke_whp", "hard", prompt, ans, "psi",
        {"q_bpd": q, "glr_scf_bbl": glr, "choke_64ths": choke},
        [],
        abs_tol=1.0,
    )


def prd_bhp_traverse(rng: random.Random) -> dict[str, Any]:
    pwh = rng.randint(180, 620)
    tvd = rng.randint(6000, 10500)
    md = tvd + rng.randint(400, 1800)
    grad = round(rng.uniform(0.28, 0.39), 3)
    fric = rng.randint(110, 380)
    ans = solvers.flowing_bhp_traverse(pwh, grad, tvd, fric)
    trap_no_fric = ans - fric
    trap_md = solvers.flowing_bhp_traverse(pwh, grad, md, fric)
    prompt = (
        f"A flowing oil well has wellhead pressure {pwh} psi, TVD = {tvd:,} ft (MD = {md:,} ft), "
        f"average flowing fluid gradient {grad} psi/ft, and total tubing friction pressure loss "
        f"of {fric} psi. Estimate the flowing bottomhole pressure in psi."
    )
    return _item(
        "production", "flowing_bhp_traverse", "easy", prompt, ans, "psi",
        {"pwh_psi": pwh, "tvd_ft": tvd, "md_ft": md, "grad_psi_ft": grad, "friction_loss_psi": fric},
        [_trap("forgot_friction_loss", trap_no_fric), _trap("used_md_instead_of_tvd", trap_md)],
        abs_tol=1.0,
    )


def prd_erosional_vel(rng: random.Random) -> dict[str, Any]:
    c_val = rng.choice([100, 125, 150])
    rho_m = round(rng.uniform(4.5, 42.0), 1)
    ans = solvers.erosional_velocity_fps(c_val, rho_m)
    prompt = (
        f"Calculate the API RP 14E erosional velocity limit (ve = C / sqrt(ρm)) in ft/s "
        f"for a multiphase production stream with mixture density ρm = {rho_m} lb/ft³ "
        f"and empirical constant C = {c_val}."
    )
    return _item(
        "production", "erosional_velocity_fps", "easy", prompt, ans, "ft/s",
        {"c_factor": c_val, "mix_density_lb_ft3": rho_m},
        [_trap("forgot_sqrt", c_val / rho_m)],
        abs_tol=0.1,
    )


# ---------------------------------------------------------------------------
# 5. Well Testing
# ---------------------------------------------------------------------------

def wt_mdh_perm(rng: random.Random) -> dict[str, Any]:
    q = rng.randint(250, 1200)
    bo = round(rng.uniform(1.12, 1.38), 2)
    mu = round(rng.uniform(0.6, 2.2), 2)
    slope = round(rng.uniform(22.0, 115.0), 1)
    h = rng.randint(18, 65)
    ans = solvers.mdh_permeability(q, bo, mu, slope, h)
    prompt = (
        f"A drawdown well test produces oil at {q:,} STB/d with Bo = {bo} rb/STB, "
        f"viscosity μ = {mu} cp, and net pay thickness h = {h} ft. "
        f"The semilog straight-line slope is m = -{slope} psi/log-cycle. "
        f"Calculate the effective oil permeability k in md."
    )
    return _item(
        "well_testing", "mdh_permeability", "medium", prompt, ans, "md",
        {"q_stb_d": q, "bo": bo, "mu_cp": mu, "slope_psi_cycle": -slope, "h_ft": h},
        [_trap("negative_permeability", -ans)],
        abs_tol=0.1,
    )


def wt_drawdown_skin(rng: random.Random) -> dict[str, Any]:
    pi = rng.randint(3200, 4600)
    slope = round(rng.uniform(35.0, 95.0), 1)
    k = round(rng.uniform(18.0, 95.0), 1)
    phi = round(rng.uniform(0.14, 0.24), 2)
    mu = round(rng.uniform(0.7, 1.9), 2)
    ct = round(rng.uniform(10.0, 22.0), 1) * 1e-6
    rw = rng.choice([0.25, 0.33, 0.35])
    target_skin = round(rng.uniform(-1.5, 8.5), 1)
    log_term = math.log10(k / (phi * mu * ct * (rw**2)))
    p1hr = round(pi - slope * (target_skin / 1.151 + log_term - 3.23), 1)
    ans = solvers.drawdown_skin(pi, p1hr, slope, k, phi, mu, ct, rw)
    prompt = (
        f"From a constant-rate oil drawdown test: pi = {pi} psi, p1hr = {p1hr} psi, "
        f"semilog slope |m| = {slope} psi/cycle, k = {k} md, φ = {phi}, μ = {mu} cp, "
        f"ct = {ct:.2e} psi^-1, and rw = {rw} ft. "
        f"Calculate the near-wellbore skin factor s (dimensionless)."
    )
    return _item(
        "well_testing", "drawdown_skin", "hard", prompt, ans, "dimensionless",
        {"pi_psi": pi, "p1hr_psi": p1hr, "abs_slope": slope, "k_md": k, "phi": phi, "mu_cp": mu, "ct": ct, "rw_ft": rw},
        [],
        abs_tol=0.15,
    )


def wt_radius_inv(rng: random.Random) -> dict[str, Any]:
    k = rng.choice([12, 28, 55, 90, 140])
    t_hr = rng.choice([12, 24, 36, 48, 72])
    phi = round(rng.uniform(0.14, 0.24), 2)
    mu = round(rng.uniform(0.6, 2.1), 2)
    ct = round(rng.uniform(10.0, 20.0), 1) * 1e-6
    ans = solvers.radius_of_investigation_ft(k, t_hr, phi, mu, ct)
    prompt = (
        f"Estimate the radius of investigation (in ft) after {t_hr} hours of transient flow "
        f"in an oil reservoir with k = {k} md, φ = {phi}, μ = {mu} cp, and ct = {ct:.2e} psi^-1. "
        f"Use ri = sqrt(k·t / (948·φ·μ·ct))."
    )
    return _item(
        "well_testing", "radius_of_investigation_ft", "medium", prompt, ans, "ft",
        {"k_md": k, "time_hr": t_hr, "phi": phi, "mu_cp": mu, "ct": ct},
        [],
        abs_tol=2.0,
    )


def wt_skin_dp(rng: random.Random) -> dict[str, Any]:
    slope = round(rng.uniform(28.0, 120.0), 1)
    skin = round(rng.uniform(1.8, 12.0), 1)
    ans = solvers.skin_pressure_drop(slope, skin)
    prompt = (
        f"A well test analysis yields a semilog slope of |m| = {slope} psi/cycle "
        f"and a positive skin factor s = {skin}. "
        f"Calculate the additional pressure drop caused by skin (Δps = 0.869·|m|·s) in psi."
    )
    return _item(
        "well_testing", "skin_pressure_drop", "easy", prompt, ans, "psi",
        {"abs_slope": slope, "skin": skin},
        [_trap("used_1.151_instead_of_0.869", 1.151 * slope * skin)],
        abs_tol=0.5,
    )


def wt_flow_eff(rng: random.Random) -> dict[str, Any]:
    pr = rng.randint(3000, 4500)
    dd = rng.randint(500, 1300)
    pwf = pr - dd
    dp_s = rng.randint(int(0.15 * dd), int(0.55 * dd))
    ans = solvers.flow_efficiency(pr, pwf, dp_s) * 100.0
    prompt = (
        f"A damaged oil well has static pressure pr = {pr:,} psi, flowing BHP pwf = {pwf:,} psi, "
        f"and skin pressure drop Δps = {dp_s} psi. "
        f"Compute the flow efficiency (FE) as a percentage (%)."
    )
    return _item(
        "well_testing", "flow_efficiency", "easy", prompt, ans, "%",
        {"pr_psi": pr, "pwf_psi": pwf, "delta_p_skin_psi": dp_s},
        [_trap("fraction_not_percent", ans / 100.0)],
        abs_tol=0.2,
    )


def wt_storage(rng: random.Random) -> dict[str, Any]:
    tbg_id = rng.choice([2.441, 2.992, 3.958, 4.892])
    grad = round(rng.uniform(0.32, 0.44), 3)
    ans = solvers.wellbore_storage_liquid(tbg_id, grad)
    prompt = (
        f"A well with a falling liquid level in tubing of internal diameter {tbg_id} in "
        f"contains fluid with a static gradient of {grad} psi/ft. "
        f"Calculate the wellbore storage constant Cs in bbl/psi (Cs = A / (5.6146·grad), "
        f"where A is the tubing cross-sectional area in ft²)."
    )
    return _item(
        "well_testing", "wellbore_storage_liquid", "hard", prompt, ans, "bbl/psi",
        {"tubing_id_in": tbg_id, "fluid_grad_psi_ft": grad},
        [],
        abs_tol=0.002,
        digits=5,
    )


# ---------------------------------------------------------------------------
# 6. Fluid Properties (PVT)
# ---------------------------------------------------------------------------

def pvt_gas_density(rng: random.Random) -> dict[str, Any]:
    p = rng.randint(1500, 4800)
    gamma_g = round(rng.uniform(0.62, 0.85), 2)
    mw = round(gamma_g * 28.96, 2)
    z = round(rng.uniform(0.78, 0.96), 2)
    temp_f = rng.randint(120, 240)
    ans = solvers.real_gas_density(p, mw, z, temp_f)
    trap_f = ans * (temp_f + 459.67) / temp_f
    prompt = (
        f"A natural gas has specific gravity γg = {gamma_g} (apparent molecular weight "
        f"M = {mw} lb/lb-mol) at pressure P = {p:,} psia and temperature T = {temp_f} °F. "
        f"If the compressibility factor is Z = {z}, calculate the real gas density in lb/ft³ "
        f"(use R = 10.7316 psi·ft³/(lb-mol·°R))."
    )
    return _item(
        "pvt", "real_gas_density", "medium", prompt, ans, "lb/ft3",
        {"pressure_psia": p, "mw": mw, "gamma_g": gamma_g, "z": z, "temp_f": temp_f},
        [_trap("used_fahrenheit_instead_of_rankine", trap_f)],
        abs_tol=0.05,
    )


def pvt_bg(rng: random.Random) -> dict[str, Any]:
    p = rng.randint(1200, 4500)
    z = round(rng.uniform(0.80, 0.95), 2)
    temp_f = rng.randint(130, 240)
    ans = solvers.gas_fvf_rcf_scf(z, temp_f, p)
    trap_rb_mscf = ans * 1000.0 / CUFT_PER_BBL
    prompt = (
        f"Compute the gas formation volume factor Bg in rcf/scf at P = {p:,} psia, "
        f"T = {temp_f} °F, and compressibility factor Z = {z} (use Bg = 0.02827·Z·T_R / P)."
    )
    return _item(
        "pvt", "gas_fvf_rcf_scf", "easy", prompt, ans, "rcf/scf",
        {"pressure_psia": p, "z": z, "temp_f": temp_f},
        [_trap("reported_rb_per_mscf", trap_rb_mscf)],
        abs_tol=0.0001,
        digits=6,
    )


def pvt_standing_pb(rng: random.Random) -> dict[str, Any]:
    rs = rng.randint(350, 950)
    gamma_g = round(rng.uniform(0.65, 0.85), 2)
    temp_f = rng.randint(135, 225)
    api = rng.randint(28, 44)
    ans = solvers.standing_bubble_point(rs, gamma_g, temp_f, api)
    prompt = (
        f"Estimate the bubble-point pressure (in psia) using Standing's correlation for a crude oil "
        f"with Rs = {rs} scf/STB, gas specific gravity γg = {gamma_g}, API gravity = {api}, "
        f"and reservoir temperature T = {temp_f} °F."
    )
    return _item(
        "pvt", "standing_bubble_point", "hard", prompt, ans, "psi",
        {"rs_scf_stb": rs, "gamma_g": gamma_g, "temp_f": temp_f, "api": api},
        [],
        abs_tol=5.0,
    )


def pvt_standing_bob(rng: random.Random) -> dict[str, Any]:
    rs = rng.randint(300, 900)
    gamma_g = round(rng.uniform(0.65, 0.85), 2)
    api = rng.randint(26, 44)
    temp_f = rng.randint(130, 220)
    ans = solvers.standing_oil_fvf(rs, gamma_g, api, temp_f)
    prompt = (
        f"Using Standing's correlation, calculate the saturated oil formation volume factor Bob "
        f"(in rb/STB) for Rs = {rs} scf/STB, gas specific gravity γg = {gamma_g}, "
        f"oil gravity = {api} °API, and reservoir temperature T = {temp_f} °F."
    )
    return _item(
        "pvt", "standing_oil_fvf", "hard", prompt, ans, "rb/STB",
        {"rs_scf_stb": rs, "gamma_g": gamma_g, "api": api, "temp_f": temp_f},
        [],
        abs_tol=0.01,
    )


def pvt_oil_gradient(rng: random.Random) -> dict[str, Any]:
    api = rng.randint(18, 48)
    ans = solvers.oil_gradient_from_api(api)
    trap_sg = api_to_sg(api)
    prompt = (
        f"A stock-tank crude oil has an API gravity of {api} °API. "
        f"Calculate its static hydrostatic pressure gradient in psi/ft "
        f"(using water gradient = 0.433 psi/ft)."
    )
    return _item(
        "pvt", "oil_gradient_from_api", "easy", prompt, ans, "psi/ft",
        {"api": api},
        [_trap("returned_specific_gravity", trap_sg), _trap("used_ppg_const", HYDROSTATIC_CONST * trap_sg)],
        abs_tol=0.002,
    )


def pvt_cg(rng: random.Random) -> dict[str, Any]:
    p = rng.randint(1200, 3800)
    z = round(rng.uniform(0.78, 0.96), 2)
    dz_dp = round(rng.uniform(-0.00018, 0.00016), 5)
    if abs(dz_dp) < 0.00003:
        dz_dp = -0.00009
    ans = solvers.real_gas_compressibility(p, z, dz_dp) * 1e6
    trap_ideal = (1.0 / p) * 1e6
    prompt = (
        f"At P = {p:,} psia, a real gas has Z = {z} and local derivative "
        f"dZ/dP = {dz_dp:.5f} psi^-1. Compute the isothermal gas compressibility cg "
        f"in units of 10^-6 psi^-1 using cg = 1/P - (1/Z)·(dZ/dP)."
    )
    return _item(
        "pvt", "real_gas_compressibility", "medium", prompt, ans, "1e-6/psi",
        {"pressure_psia": p, "z": z, "dz_dp": dz_dp},
        [_trap("assumed_ideal_gas", trap_ideal)],
        abs_tol=1.0,
    )


DOMAIN_BUILDERS: dict[str, tuple[str, list[ProblemBuilder]]] = {
    "reservoir": ("RES", [res_ooip, res_ogip, res_recovery_factor, res_darcy_oil, res_darcy_gas, res_total_compressibility]),
    "petrophysics": ("PET", [pet_density_porosity, pet_sonic_porosity, pet_nd_porosity, pet_archie_sw, pet_larionov_vsh, pet_hcpv]),
    "drilling": ("DRL", [drl_hydrostatic, drl_ecd, drl_kill_mw, drl_maasp, drl_annular_vel, drl_bottoms_up]),
    "production": ("PRD", [prd_pi, prd_vogel, prd_fetkovich, prd_gilbert_choke, prd_bhp_traverse, prd_erosional_vel]),
    "well_testing": ("WLT", [wt_mdh_perm, wt_drawdown_skin, wt_radius_inv, wt_skin_dp, wt_flow_eff, wt_storage]),
    "pvt": ("PVT", [pvt_gas_density, pvt_bg, pvt_standing_pb, pvt_standing_bob, pvt_oil_gradient, pvt_cg]),
}
