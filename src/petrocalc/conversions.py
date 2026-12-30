"""Field and SI unit constants and conversion helpers for petroleum engineering."""

from __future__ import annotations

ACRE_TO_SQFT = 43560.0
CUFT_PER_BBL = 5.6145833333
ACREFT_TO_BBL = 7758.0
GAL_PER_BBL = 42.0
HYDROSTATIC_CONST = 0.052
FRESH_WATER_GRADIENT = 0.433
GAS_CONSTANT_FIELD = 10.7316
STD_PRESSURE_PSIA = 14.696
STD_TEMP_R = 519.67
ANNULAR_CAP_DENOM = 1029.4
ANNULAR_VEL_CONST = 24.51
DARCY_OIL_CONST = 0.00708
DARCY_GAS_DENOM = 1424.0


def f_to_rankine(temp_f: float) -> float:
    """Convert degrees Fahrenheit to degrees Rankine."""
    return temp_f + 459.67


def c_to_rankine(temp_c: float) -> float:
    """Convert degrees Celsius to degrees Rankine."""
    return (temp_c * 9.0 / 5.0 + 32.0) + 459.67


def ft_to_m(length_ft: float) -> float:
    return length_ft * 0.3048


def m_to_ft(length_m: float) -> float:
    return length_m / 0.3048


def psi_to_kpa(pressure_psi: float) -> float:
    return pressure_psi * 6.894757293


def kpa_to_psi(pressure_kpa: float) -> float:
    return pressure_kpa / 6.894757293


def bar_to_psi(pressure_bar: float) -> float:
    return pressure_bar * 14.5037738


def bbl_to_cuft(vol_bbl: float) -> float:
    return vol_bbl * CUFT_PER_BBL


def cuft_to_bbl(vol_cuft: float) -> float:
    return vol_cuft / CUFT_PER_BBL


def gpm_to_bbl_per_min(flow_gpm: float) -> float:
    return flow_gpm / GAL_PER_BBL


def api_to_sg(api: float) -> float:
    """Convert API gravity to oil specific gravity (water = 1.0)."""
    return 141.5 / (131.5 + api)


def sg_to_api(sg: float) -> float:
    """Convert oil specific gravity to API gravity."""
    return (141.5 / sg) - 131.5


def normalize_unit(unit: str) -> str:
    """Canonicalize common spelling/casing variants of oilfield units."""
    cleaned = unit.strip().lower().replace(" ", "")
    cleaned = cleaned.replace("³", "3").replace("²", "2").replace("°", "")
    aliases = {
        "psia": "psi",
        "psig": "psi",
        "psi": "psi",
        "psi/ft": "psi/ft",
        "psift": "psi/ft",
        "ppg": "ppg",
        "lb/gal": "ppg",
        "lbm/gal": "ppg",
        "lb/ft3": "lb/ft3",
        "lbm/ft3": "lb/ft3",
        "pcf": "lb/ft3",
        "stb": "stb",
        "mmstb": "mmstb",
        "stb/d": "stb/d",
        "stb/day": "stb/d",
        "bpd": "stb/d",
        "bbl/d": "stb/d",
        "stb/d/psi": "stb/d/psi",
        "bpd/psi": "stb/d/psi",
        "scf": "scf",
        "mscf": "mscf",
        "mmscf": "mmscf",
        "bscf": "bscf",
        "bcf": "bscf",
        "mscf/d": "mscf/d",
        "mcf/d": "mscf/d",
        "mmscf/d": "mmscf/d",
        "rcf/scf": "rcf/scf",
        "ft3/scf": "rcf/scf",
        "rb/mscf": "rb/mscf",
        "bbl/mscf": "rb/mscf",
        "rb/stb": "rb/stb",
        "bbl/stb": "rb/stb",
        "bbl/psi": "bbl/psi",
        "ft": "ft",
        "feet": "ft",
        "ft/min": "ft/min",
        "fpm": "ft/min",
        "ft/s": "ft/s",
        "fps": "ft/s",
        "min": "min",
        "mins": "min",
        "minutes": "min",
        "md": "md",
        "millidarcy": "md",
        "millidarcies": "md",
        "pct": "%",
        "percent": "%",
        "%": "%",
        "frac": "fraction",
        "fraction": "fraction",
        "dim": "dimensionless",
        "dimensionless": "dimensionless",
        "unitless": "dimensionless",
        "sg": "dimensionless",
        "1/psi": "1/psi",
        "psi^-1": "1/psi",
        "psi-1": "1/psi",
        "1e-6/psi": "1e-6/psi",
        "micropsi": "1e-6/psi",
    }
    return aliases.get(cleaned, cleaned)


# Conversion factors (source_unit -> target_unit) for detecting unit_mismatch errors.
CONVERSION_PAIRS: dict[tuple[str, str], float] = {
    ("mmstb", "stb"): 1e6,
    ("stb", "mmstb"): 1e-6,
    ("bscf", "mmscf"): 1e3,
    ("mmscf", "bscf"): 1e-3,
    ("bscf", "mscf"): 1e6,
    ("mscf", "bscf"): 1e-6,
    ("bscf", "scf"): 1e9,
    ("scf", "bscf"): 1e-9,
    ("mmscf", "mscf"): 1e3,
    ("mscf", "mmscf"): 1e-3,
    ("%", "fraction"): 0.01,
    ("fraction", "%"): 100.0,
    ("ft/s", "ft/min"): 60.0,
    ("ft/min", "ft/s"): 1.0 / 60.0,
    ("rcf/scf", "rb/mscf"): 1000.0 / CUFT_PER_BBL,
    ("rb/mscf", "rcf/scf"): CUFT_PER_BBL / 1000.0,
    ("1/psi", "1e-6/psi"): 1e6,
    ("1e-6/psi", "1/psi"): 1e-6,
    ("psi", "kpa"): 6.894757293,
    ("kpa", "psi"): 1.0 / 6.894757293,
}
