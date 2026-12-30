# Equations & Constants

All reference calculations in `src/petrocalc/solvers.py` use standard petroleum engineering field equations and unit conventions.

## Key constants

| Constant | Value | Meaning |
|---|---:|---|
| `ACRE_TO_SQFT` | `43560.0` | ft² per acre |
| `SQFT_TO_BBL` | `5.614583333` | ft³ per US oilfield barrel (`42 gal`) |
| `ACREFT_TO_BBL` | `7758.3673` | bbl per acre-ft (`43560 / 5.614583333`) |
| `HYDROSTATIC_CONST` | `0.052` | psi / (ppg · ft) |
| `GAS_CONSTANT_FIELD` | `10.7316` | psi · ft³ / (lb-mol · °R) |
| `FRESH_WATER_GRADIENT` | `0.433` | psi / ft (SG = 1.0) |
| `ANNULAR_CAP_DENOM` | `1029.4` | in² · ft / bbl |
| `ANNULAR_VEL_CONST` | `24.51` | (ft/min) · in² / gpm |
| `RADIAL_DARCY_OIL` | `0.00708` | oilfield Darcy constant for STB/d |
| `RADIAL_DARCY_GAS` | `1424.0` | oilfield gas pseudo-pressure approximation denominator (Mscf/d) |

## Domains (36 equations)

1. **Reservoir engineering**: Volumetric OOIP, volumetric OGIP, recovery factor, steady-state radial oil flow, semi-steady radial gas flow, total system compressibility.
2. **Petrophysics**: Density porosity, Wyllie sonic porosity, neutron-density RMS porosity, Archie water saturation, Larionov Tertiary shale volume, hydrocarbon pore volume (HCPV).
3. **Drilling engineering**: Hydrostatic pressure, ECD, kill mud weight, MAASP, annular velocity, bottoms-up circulation time.
4. **Production engineering**: Productivity index, Vogel IPR, Fetkovich gas deliverability, Gilbert choke pressure, flowing bottomhole pressure traverse, API RP 14E erosional velocity.
5. **Well testing**: MDH permeability, drawdown skin factor, radius of investigation, skin pressure drop, flow efficiency, liquid-level wellbore storage constant.
6. **Fluid properties (PVT)**: Real gas density, gas formation volume factor (`Bg`), Standing bubble-point pressure, Standing saturated oil FVF (`Bob`), API-to-specific-gravity / fluid gradient, real-gas isothermal compressibility.

## References

- Craft, B. C., & Hawkins, M. F. *Applied Petroleum Reservoir Engineering*.
- Bourgoyne, A. T., et al. *Applied Drilling Engineering* (SPE Textbook Series).
- Economides, M. J., Hill, A. D., Ehlig-Economides, C., & Zhu, D. *Petroleum Production Systems*.
- Lee, J. *Well Testing* (SPE Textbook Series).
- McCain, W. D. *The Properties of Petroleum Fluids*.
- API RP 14E: *Recommended Practice for Design and Installation of Offshore Production Platform Piping Systems*.
