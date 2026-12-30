"""Reference petroleum engineering equations (field units)."""

from __future__ import annotations

import math

from petrocalc.conversions import (
    ACRE_TO_SQFT,
    ACREFT_TO_BBL,
    ANNULAR_CAP_DENOM,
    ANNULAR_VEL_CONST,
    CUFT_PER_BBL,
    DARCY_GAS_DENOM,
    DARCY_OIL_CONST,
    FRESH_WATER_GRADIENT,
    GAS_CONSTANT_FIELD,
    HYDROSTATIC_CONST,
    api_to_sg,
    f_to_rankine,
)


# ---------------------------------------------------------------------------
# 1. Reservoir Engineering
# ---------------------------------------------------------------------------

def ooip_volumetric(area_acres: float, net_pay_ft: float, phi: float, sw: float, bo: float) -> float:
    """Volumetric original oil in place in STB."""
    return ACREFT_TO_BBL * area_acres * net_pay_ft * phi * (1.0 - sw) / bo


def ogip_volumetric(area_acres: float, net_pay_ft: float, phi: float, sw: float, bg_rcf_scf: float) -> float:
    """Volumetric original gas in place in SCF."""
    return ACRE_TO_SQFT * area_acres * net_pay_ft * phi * (1.0 - sw) / bg_rcf_scf


def recovery_factor_pct(cum_oil_mmstb: float, ooip_mmstb: float) -> float:
    """Oil recovery factor as a percentage."""
    return (cum_oil_mmstb / ooip_mmstb) * 100.0


def darcy_radial_oil_rate(
    k_md: float,
    h_ft: float,
    pe_psi: float,
    pwf_psi: float,
    mu_cp: float,
    bo: float,
    re_ft: float,
    rw_ft: float,
    skin: float = 0.0,
) -> float:
    """Steady-state radial oil inflow rate in STB/d."""
    denom = mu_cp * bo * (math.log(re_ft / rw_ft) + skin)
    return DARCY_OIL_CONST * k_md * h_ft * (pe_psi - pwf_psi) / denom


def darcy_radial_gas_rate(
    k_md: float,
    h_ft: float,
    pe_psi: float,
    pwf_psi: float,
    mu_g_cp: float,
    z: float,
    temp_f: float,
    re_ft: float,
    rw_ft: float,
    skin: float = 0.0,
) -> float:
    """Pseudo-steady-state radial dry gas rate in Mscf/d."""
    temp_r = f_to_rankine(temp_f)
    denom = DARCY_GAS_DENOM * mu_g_cp * z * temp_r * (math.log(re_ft / rw_ft) - 0.75 + skin)
    return k_md * h_ft * (pe_psi**2 - pwf_psi**2) / denom


def total_compressibility(
    so: float, co: float, sw: float, cw: float, sg: float, cg: float, cf: float
) -> float:
    """Total system compressibility (same units as input compressibilities)."""
    return so * co + sw * cw + sg * cg + cf


# ---------------------------------------------------------------------------
# 2. Petrophysics
# ---------------------------------------------------------------------------

def density_porosity(rho_ma: float, rho_b: float, rho_f: float) -> float:
    """Porosity from bulk density log (fraction)."""
    return (rho_ma - rho_b) / (rho_ma - rho_f)


def wyllie_sonic_porosity(dt_log: float, dt_ma: float, dt_f: float) -> float:
    """Wyllie time-average sonic porosity (fraction)."""
    return (dt_log - dt_ma) / (dt_f - dt_ma)


def neutron_density_porosity(phi_n: float, phi_d: float) -> float:
    """Root-mean-square neutron-density porosity (fraction)."""
    return math.sqrt(0.5 * (phi_n**2 + phi_d**2))


def archie_water_saturation(
    a: float, rw: float, phi: float, rt: float, m: float = 2.0, n: float = 2.0
) -> float:
    """Archie water saturation (fraction)."""
    return ((a * rw) / ((phi**m) * rt)) ** (1.0 / n)


def larionov_tertiary_vsh(gr: float, gr_clean: float, gr_shale: float) -> float:
    """Larionov (1969) Tertiary shale volume fraction from gamma ray log."""
    igr = (gr - gr_clean) / (gr_shale - gr_clean)
    return 0.083 * (2.0 ** (3.7 * igr) - 1.0)


def hydrocarbon_pore_volume_ft(net_pay_ft: float, phi: float, sw: float) -> float:
    """Hydrocarbon pore thickness h * phi * (1 - Sw) in ft."""
    return net_pay_ft * phi * (1.0 - sw)


# ---------------------------------------------------------------------------
# 3. Drilling Engineering
# ---------------------------------------------------------------------------

def hydrostatic_pressure(mud_weight_ppg: float, tvd_ft: float) -> float:
    """Hydrostatic pressure in psi."""
    return HYDROSTATIC_CONST * mud_weight_ppg * tvd_ft


def ecd_ppg(mud_weight_ppg: float, annular_loss_psi: float, tvd_ft: float) -> float:
    """Equivalent circulating density in ppg."""
    return mud_weight_ppg + annular_loss_psi / (HYDROSTATIC_CONST * tvd_ft)


def kill_mud_weight(mud_weight_ppg: float, sidpp_psi: float, tvd_ft: float) -> float:
    """Kill mud weight required to balance formation pressure (ppg)."""
    return mud_weight_ppg + sidpp_psi / (HYDROSTATIC_CONST * tvd_ft)


def maasp_psi(frac_grad_ppg: float, mud_weight_ppg: float, shoe_tvd_ft: float) -> float:
    """Maximum allowable annular surface pressure in psi."""
    return HYDROSTATIC_CONST * (frac_grad_ppg - mud_weight_ppg) * shoe_tvd_ft


def annular_velocity_fpm(flow_gpm: float, hole_in: float, pipe_od_in: float) -> float:
    """Average annular velocity in ft/min."""
    return ANNULAR_VEL_CONST * flow_gpm / (hole_in**2 - pipe_od_in**2)


def bottoms_up_minutes(hole_in: float, pipe_od_in: float, md_ft: float, pump_bpm: float) -> float:
    """Annular bottoms-up circulation time in minutes."""
    annular_vol_bbl = ((hole_in**2 - pipe_od_in**2) / ANNULAR_CAP_DENOM) * md_ft
    return annular_vol_bbl / pump_bpm


# ---------------------------------------------------------------------------
# 4. Production Engineering
# ---------------------------------------------------------------------------

def productivity_index(q_stb_d: float, pr_psi: float, pwf_psi: float) -> float:
    """Linear oil productivity index in STB/d/psi."""
    return q_stb_d / (pr_psi - pwf_psi)


def vogel_oil_rate(q_max: float, pr_psi: float, pwf_psi: float) -> float:
    """Vogel (1968) solution-gas drive oil rate in STB/d."""
    ratio = pwf_psi / pr_psi
    return q_max * (1.0 - 0.2 * ratio - 0.8 * (ratio**2))


def fetkovich_gas_rate(c_coeff: float, pr_psi: float, pwf_psi: float, n_exp: float) -> float:
    """Fetkovich back-pressure gas deliverability rate in Mscf/d."""
    return c_coeff * ((pr_psi**2 - pwf_psi**2) ** n_exp)


def gilbert_choke_whp(q_oil_bpd: float, glr_scf_bbl: float, choke_64ths: float) -> float:
    """Gilbert (1954) critical choke wellhead pressure in psi."""
    return 10.0 * q_oil_bpd * (glr_scf_bbl**0.546) / (choke_64ths**1.89)


def flowing_bhp_traverse(
    pwh_psi: float, avg_grad_psi_ft: float, tvd_ft: float, friction_loss_psi: float
) -> float:
    """Flowing bottomhole pressure from wellhead pressure and traverse losses (psi)."""
    return pwh_psi + avg_grad_psi_ft * tvd_ft + friction_loss_psi


def erosional_velocity_fps(c_factor: float, mix_density_lb_ft3: float) -> float:
    """API RP 14E erosional velocity limit in ft/s."""
    return c_factor / math.sqrt(mix_density_lb_ft3)


# ---------------------------------------------------------------------------
# 5. Well Testing
# ---------------------------------------------------------------------------

def mdh_permeability(
    q_stb_d: float, bo: float, mu_cp: float, slope_psi_cycle: float, h_ft: float
) -> float:
    """Permeability from semilog (MDH/Horner) slope in md."""
    return 162.6 * q_stb_d * bo * mu_cp / (abs(slope_psi_cycle) * h_ft)


def drawdown_skin(
    pi_psi: float,
    p1hr_psi: float,
    slope_psi_cycle: float,
    k_md: float,
    phi: float,
    mu_cp: float,
    ct_psi_inv: float,
    rw_ft: float,
) -> float:
    """Skin factor from a drawdown semilog straight line."""
    m_abs = abs(slope_psi_cycle)
    log_term = math.log10(k_md / (phi * mu_cp * ct_psi_inv * (rw_ft**2)))
    return 1.151 * ((pi_psi - p1hr_psi) / m_abs - log_term + 3.23)


def radius_of_investigation_ft(
    k_md: float, time_hr: float, phi: float, mu_cp: float, ct_psi_inv: float
) -> float:
    """Transient pressure radius of investigation in ft."""
    return math.sqrt((k_md * time_hr) / (948.0 * phi * mu_cp * ct_psi_inv))


def skin_pressure_drop(slope_psi_cycle: float, skin: float) -> float:
    """Additional pressure drop due to near-wellbore skin in psi."""
    return 0.869 * abs(slope_psi_cycle) * skin


def flow_efficiency(pr_psi: float, pwf_psi: float, delta_p_skin: float) -> float:
    """Flow efficiency ratio (dimensionless)."""
    drawdown = pr_psi - pwf_psi
    return (drawdown - delta_p_skin) / drawdown


def wellbore_storage_liquid(tubing_id_in: float, fluid_grad_psi_ft: float) -> float:
    """Falling/rising liquid-level wellbore storage constant in bbl/psi."""
    area_sqft = math.pi * ((tubing_id_in / 12.0) ** 2) / 4.0
    return area_sqft / (CUFT_PER_BBL * fluid_grad_psi_ft)


# ---------------------------------------------------------------------------
# 6. Fluid Properties (PVT)
# ---------------------------------------------------------------------------

def real_gas_density(pressure_psia: float, mw: float, z: float, temp_f: float) -> float:
    """Real gas density in lb/ft³."""
    temp_r = f_to_rankine(temp_f)
    return (pressure_psia * mw) / (z * GAS_CONSTANT_FIELD * temp_r)


def gas_fvf_rcf_scf(z: float, temp_f: float, pressure_psia: float) -> float:
    """Gas formation volume factor Bg in rcf/scf."""
    return 0.02827 * z * f_to_rankine(temp_f) / pressure_psia


def standing_bubble_point(rs_scf_stb: float, gamma_g: float, temp_f: float, api: float) -> float:
    """Standing (1947) bubble-point pressure correlation in psia."""
    exponent = 0.00091 * temp_f - 0.0125 * api
    return 18.2 * (((rs_scf_stb / gamma_g) ** 0.83) * (10.0**exponent) - 1.4)


def standing_oil_fvf(rs_scf_stb: float, gamma_g: float, api: float, temp_f: float) -> float:
    """Standing (1947) saturated oil formation volume factor Bob in rb/STB."""
    gamma_o = api_to_sg(api)
    f_param = rs_scf_stb * math.sqrt(gamma_g / gamma_o) + 1.25 * temp_f
    return 0.9759 + 0.00012 * (f_param**1.2)


def oil_gradient_from_api(api: float) -> float:
    """Static oil pressure gradient in psi/ft from API gravity."""
    return FRESH_WATER_GRADIENT * api_to_sg(api)


def real_gas_compressibility(pressure_psia: float, z: float, dz_dp: float) -> float:
    """Isothermal real gas compressibility cg in 1/psi."""
    return (1.0 / pressure_psia) - (1.0 / z) * dz_dp
