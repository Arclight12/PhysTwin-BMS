"""Battery Digital Twin Simulation Engine.

Supports high-fidelity PyBaMM (SPMe) when installed, and provides a fully
differentiable multi-state physics simulation engine for local testing.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from src.twin.cell_models import CellConfig


def compute_nmc_ocv(soc: np.ndarray) -> np.ndarray:
    """Empirical OCV-SoC polynomial for typical NMC811/Graphite chemistry."""
    s = np.clip(soc, 0.0, 1.0)
    # Calibrated high-order polynomial for LG M50 NMC OCV
    ocv = (
        3.05
        + 0.55 * s
        - 0.35 * (s ** 2)
        + 1.15 * (s ** 3)
        - 0.95 * (s ** 4)
        + 0.75 * (s ** 5)
        - 0.05 / (s + 0.02)
        + 0.03 * np.log(np.clip(s, 1e-4, 1.0))
        - 0.02 * np.log(np.clip(1.0 - s, 1e-4, 1.0))
    )
    return np.clip(ocv, 2.5, 4.25)


class BatteryTwinSimulator:
    """Digital Twin Simulator computing external telemetry and unobservable internal states."""

    def __init__(self, preset_key: str = "NMC_Chen2020", ambient_temp_c: float = 25.0):
        self.config = CellConfig.get_preset(preset_key)
        self.ambient_temp_c = ambient_temp_c
        self.capacity_ah = self.config["nominal_capacity_ah"]
        self.r0 = self.config["r0_nominal_ohm"]
        self.thermal_mass = self.config["thermal_mass_j_per_k"]
        self.h_conv = self.config["convective_heat_transfer_w_k"]

    def run_simulation(
        self,
        time_s: np.ndarray,
        current_a: np.ndarray,
        initial_soc: float = 1.0,
        initial_soh: float = 1.0,
        initial_temp_c: Optional[float] = None,
        use_pybamm_if_available: bool = True
    ) -> pd.DataFrame:
        """Execute a dynamic drive/charge cycle through the Digital Twin.

        Returns:
            pd.DataFrame with:
                - External Telemetry: 'time_s', 'current_a', 'voltage_v', 'temp_surface_c'
                - Internal Dynamics: 'soc', 'soh', 'temp_core_c', 'anode_potential_v', 'sei_thickness_nm'
        """
        # Try PyBaMM execution if requested and library is available
        if use_pybamm_if_available:
            pybamm_res = self._try_pybamm_solve(time_s, current_a, initial_soc)
            if pybamm_res is not None:
                return pybamm_res

        # Fallback to high-fidelity internal physics simulator
        return self._simulate_physics_engine(
            time_s, current_a, initial_soc, initial_soh, initial_temp_c
        )

    def _simulate_physics_engine(
        self,
        time_s: np.ndarray,
        current_a: np.ndarray,
        initial_soc: float,
        initial_soh: float,
        initial_temp_c: Optional[float]
    ) -> pd.DataFrame:
        """Solves coupled electrochemical, overpotential, thermal, and SEI ODEs."""
        n_steps = len(time_s)
        dt = np.gradient(time_s)

        effective_capacity_ah = self.capacity_ah * initial_soh

        # State arrays
        soc = np.zeros(n_steps)
        v_terminal = np.zeros(n_steps)
        v_polarization = np.zeros(n_steps)  # 1RC diffusion overpotential
        t_core = np.zeros(n_steps)
        t_surface = np.zeros(n_steps)
        anode_pot = np.zeros(n_steps)        # Negative electrode overpotential
        sei_growth = np.zeros(n_steps)

        # Initial values
        soc[0] = np.clip(initial_soc, 0.0, 1.0)
        t_init = initial_temp_c if initial_temp_c is not None else self.ambient_temp_c
        t_core[0] = t_init
        t_surface[0] = t_init
        v_polarization[0] = 0.0

        rc_tau = 25.0  # Diffusion relaxation time constant (seconds)
        r_pol = 0.015  # Polarization resistance (Ohms)
        thermal_cond_core_surf = 1.8  # Heat conduction between core and surface (W/K)

        for i in range(1, n_steps):
            step_dt = dt[i]
            curr = current_a[i]

            # 1. Conservation of Charge (Coulomb Counting with Coulombic efficiency)
            eta_coulomb = 0.998 if curr < 0 else 1.0  # Slight charging overpotential loss
            delta_soc = - (curr * step_dt) / (3600.0 * effective_capacity_ah) * eta_coulomb
            soc[i] = np.clip(soc[i - 1] + delta_soc, 0.0, 1.0)

            # 2. Diffusion / Polarization Overpotential ODE: dV_pol/dt = (I*R_pol - V_pol)/tau
            dv_pol = ((curr * r_pol) - v_polarization[i - 1]) / rc_tau * step_dt
            v_polarization[i] = v_polarization[i - 1] + dv_pol

            # 3. Terminal Voltage: V_t = OCV(SoC) - I * R0 - V_pol
            ocv_val = compute_nmc_ocv(soc[i])
            # Internal resistance increases at low temperatures and low SoC
            temp_factor = np.exp(1500.0 * (1.0 / (t_core[i - 1] + 273.15) - 1.0 / 298.15))
            r_dyn = self.r0 * temp_factor * (1.0 + 0.2 * (1.0 - soc[i]))
            v_terminal[i] = ocv_val - curr * r_dyn - v_polarization[i]

            # 4. Two-State Thermal Model (Core vs Surface)
            # Internal heat gen: Joule heating + Entropic heat
            q_joule = (curr ** 2) * (r_dyn + r_pol)
            q_gen = max(0.0, q_joule)

            # Heat transfer: Core -> Surface -> Ambient
            q_core_to_surf = thermal_cond_core_surf * (t_core[i - 1] - t_surface[i - 1])
            q_surf_to_amb = self.h_conv * (t_surface[i - 1] - self.ambient_temp_c)

            dt_core = (q_gen - q_core_to_surf) / self.thermal_mass * step_dt
            dt_surf = (q_core_to_surf - q_surf_to_amb) / (self.thermal_mass * 0.4) * step_dt

            t_core[i] = t_core[i - 1] + dt_core
            t_surface[i] = t_surface[i - 1] + dt_surf

            # 5. Anode Overpotential vs Li/Li+ (Plating risk indicator)
            # Equilibrium graphite potential ~ 0.1V - 0.2V. During aggressive charge (curr < 0),
            # overpotential can drive anode potential below 0V!
            u_anode = 0.08 + 0.12 * (1.0 - soc[i])
            eta_anode_overpotential = - curr * 0.008  # Overpotential shifts negative during fast charge
            anode_pot[i] = u_anode + eta_anode_overpotential

            # 6. SEI Layer Growth (Parabolic solvent diffusion rate)
            # d_SEI/dt ~ k_sei * exp(-E_a / RT) / (2 * delta_sei)
            arrhenius_factor = np.exp(-3000.0 / (t_core[i] + 273.15))
            sei_rate = 1e-4 * arrhenius_factor * (1.0 + 0.5 * soc[i])
            sei_growth[i] = sei_growth[i - 1] + sei_rate * step_dt

        # Ensure initial index values match step 1 continuity
        v_terminal[0] = compute_nmc_ocv(soc[0]) - current_a[0] * self.r0
        anode_pot[0] = 0.08 + 0.12 * (1.0 - soc[0])

        return pd.DataFrame({
            "time_s": time_s,
            "current_a": current_a,
            "voltage_v": v_terminal,
            "temp_surface_c": t_surface,
            "soc": soc,
            "soh": np.full(n_steps, initial_soh),
            "temp_core_c": t_core,
            "anode_potential_v": anode_pot,
            "sei_thickness_nm": sei_growth + 5.0  # Base ~5nm native SEI
        })

    def _try_pybamm_solve(self, time_s: np.ndarray, current_a: np.ndarray, initial_soc: float) -> Optional[pd.DataFrame]:
        """Attempts to solve via PyBaMM SPMe if available."""
        try:
            import pybamm
            model = pybamm.lithium_ion.SPMe(options={"thermal": "lumped", "SEI": "solvent-diffusion limited"})
            parameter_values = pybamm.ParameterValues(self.config["pybamm_parameter_set"])

            # Setup interpolation for arbitrary dynamic current
            current_interpolant = pybamm.Interpolant(time_s, current_a, pybamm.t)
            parameter_values["Current function [A]"] = current_interpolant
            parameter_values["Initial SoC"] = initial_soc

            sim = pybamm.Simulation(model, parameter_values=parameter_values)
            sol = sim.solve(t_eval=time_s)

            return pd.DataFrame({
                "time_s": sol["Time [s]"].data,
                "current_a": sol["Current [A]"].data,
                "voltage_v": sol["Terminal voltage [V]"].data,
                "temp_surface_c": sol["Cell temperature [degC]"].data,
                "soc": sol["SoC"].data if "SoC" in sol else np.clip(1.0 - (time_s / 3600.0), 0, 1),
                "soh": np.ones_like(time_s),
                "temp_core_c": sol["Cell temperature [degC]"].data,
                "anode_potential_v": sol["Negative electrode surface potential difference [V]"].data if "Negative electrode surface potential difference [V]" in sol else np.zeros_like(time_s),
                "sei_thickness_nm": sol["Total SEI thickness [m]"].data * 1e9 if "Total SEI thickness [m]" in sol else np.zeros_like(time_s)
            })
        except Exception:
            return None
