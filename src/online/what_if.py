"""Forward Predictive 'What-If' Simulation Engine for Digital Twins.

Simulates projected operational scenarios (e.g. extreme fast-charging in cold weather)
faster than real-time to detect internal risks (lithium plating and core overheating).
"""

import numpy as np
from typing import Dict, Any, List
from src.twin.simulator import compute_nmc_ocv


class PredictiveSafetyEvaluator:
    """Evaluates upcoming operational trajectories against unobservable internal safety margins."""

    def __init__(self, nominal_capacity_ah: float = 5.0):
        self.q_nom = nominal_capacity_ah

    def evaluate_charging_protocol(
        self,
        current_soc: float,
        current_temp_c: float,
        current_r0_ohm: float,
        target_charge_c_rate: float = 2.5,
        duration_s: int = 1200,
        dt: float = 1.0
    ) -> Dict[str, Any]:
        """Simulates candidate fast-charge profile to detect lithium plating and thermal risks.

        Args:
            current_soc: Starting SoC (0.0 to 1.0).
            current_temp_c: Current cell temperature (°C).
            current_r0_ohm: Current aging internal resistance (Ohms).
            target_charge_c_rate: Demanded C-rate (e.g. 2.5C fast charge).
            duration_s: Requested charging duration (s).

        Returns:
            Dictionary with safety assessment, plating risk flag, peak core temp, and safe max C-rate.
        """
        steps = int(duration_s / dt)
        soc_sim = np.zeros(steps)
        anode_pot_sim = np.zeros(steps)
        temp_core_sim = np.zeros(steps)
        voltage_sim = np.zeros(steps)

        soc_sim[0] = current_soc
        temp_core_sim[0] = current_temp_c

        charge_current_a = - target_charge_c_rate * self.q_nom  # Negative for charge
        thermal_mass = 70.0
        h_cooling = 6.0

        lithium_plating_detected = False
        plating_onset_time_s = None
        max_core_temp = current_temp_c

        for i in range(1, steps):
            # 1. State update
            delta_soc = - (charge_current_a * dt) / (3600.0 * self.q_nom)
            soc_sim[i] = min(1.0, soc_sim[i - 1] + delta_soc)

            # 2. Temperature evolution
            r_dyn = current_r0_ohm * np.exp(1200.0 * (1.0 / (temp_core_sim[i - 1] + 273.15) - 1.0 / 298.15))
            q_gen = (charge_current_a ** 2) * r_dyn
            q_loss = h_cooling * (temp_core_sim[i - 1] - 25.0)
            temp_core_sim[i] = temp_core_sim[i - 1] + (q_gen - q_loss) / thermal_mass * dt

            # 3. Voltage check
            ocv = compute_nmc_ocv(np.array([soc_sim[i]]))[0]
            voltage_sim[i] = ocv - charge_current_a * r_dyn

            # 4. Anode Overpotential vs Li/Li+ (Critical for Plating)
            # Low temperature + high charge current dramatically drives anode potential negative
            temp_penalty = max(0.0, (20.0 - temp_core_sim[i]) * 0.003)
            u_anode = 0.08 + 0.10 * (1.0 - soc_sim[i])
            eta_anode = u_anode - abs(charge_current_a) * 0.007 - temp_penalty
            anode_pot_sim[i] = eta_anode

            if eta_anode < 0.0 and not lithium_plating_detected:
                lithium_plating_detected = True
                plating_onset_time_s = i * dt

            if temp_core_sim[i] > max_core_temp:
                max_core_temp = temp_core_sim[i]

            # Stop simulation if voltage hits 4.25V cutoff
            if voltage_sim[i] >= 4.25:
                break

        # Calculate maximum safe charging rate that keeps anode potential > +5mV
        safe_c_rate = target_charge_c_rate
        if lithium_plating_detected:
            # Derate proportionally based on how negative the potential went
            min_pot = float(np.min(anode_pot_sim[:i]))
            derate_factor = max(0.3, 1.0 + min_pot / 0.1)
            safe_c_rate = round(target_charge_c_rate * derate_factor, 2)

        return {
            "safe_to_proceed": not lithium_plating_detected and max_core_temp < 55.0,
            "lithium_plating_risk": lithium_plating_detected,
            "plating_onset_time_s": plating_onset_time_s,
            "peak_core_temp_c": float(max_core_temp),
            "final_soc": float(soc_sim[i]),
            "recommended_safe_c_rate": safe_c_rate
        }
