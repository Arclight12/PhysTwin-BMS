"""State of Health (SoH), Mechanistic Aging, and Knee-Point Prognostics."""

import numpy as np
from typing import Dict, Any, Tuple, Optional


class HealthPrognosticModel:
    """Multi-cycle battery degradation model tracking LLI, LAM, and non-linear knee points."""

    def __init__(self, nominal_capacity_ah: float = 5.0, nominal_r0_ohm: float = 0.025):
        self.q_nom = nominal_capacity_ah
        self.r0_nom = nominal_r0_ohm

    def simulate_degradation_trajectory(
        self,
        total_cycles: int = 1200,
        avg_c_rate: float = 1.0,
        avg_ambient_temp_c: float = 25.0,
        depth_of_discharge: float = 0.8,
        knee_acceleration_cycle: int = 800
    ) -> Dict[str, np.ndarray]:
        """Simulates multi-cycle aging with early linear SEI growth and late-stage knee-point.

        Returns:
            Dictionary containing:
                - 'cycles': Cycle numbers
                - 'soh': Capacity retention (1.0 down to 0.7)
                - 'capacity_ah': Usable capacity in Ah
                - 'resistance_ohm': Internal ohmic resistance
                - 'lli_fraction': Loss of Lithium Inventory
                - 'lam_fraction': Loss of Active Material
                - 'knee_point_cycle': Index of detected knee point
        """
        cycles = np.arange(1, total_cycles + 1)

        # 1. Temperature & C-rate Arrhenius stress factor
        temp_k = avg_ambient_temp_c + 273.15
        arrhenius_stress = np.exp(1200.0 * (1.0 / 298.15 - 1.0 / temp_k))
        rate_stress = (avg_c_rate ** 1.2) * (depth_of_discharge ** 1.5)

        # 2. Stage 1: Linear/Sub-diffusive SEI growth (Loss of Lithium Inventory)
        k_sei = 0.00015 * arrhenius_stress * rate_stress
        lli = k_sei * (cycles ** 0.6)

        # 3. Stage 2: Loss of Active Material (Particle fatigue / micro-cracking)
        k_lam = 0.00008 * rate_stress
        lam = k_lam * (cycles ** 0.8)

        # 4. Stage 3: Knee-Point Non-Linear Transition (Triggered when LLI causes negative anode saturation)
        # Sigmoidal exponential surge after knee_acceleration_cycle
        knee_steepness = 0.015
        knee_surge = 0.15 / (1.0 + np.exp(-knee_steepness * (cycles - knee_acceleration_cycle)))

        # Composite capacity fade
        total_degradation = lli + 0.5 * lam + knee_surge
        soh = np.clip(1.0 - total_degradation, 0.5, 1.0)
        capacity_ah = self.q_nom * soh

        # Resistance growth (increases inversely with SOH and with SEI film thickness)
        resistance = self.r0_nom * (1.0 + 1.2 * (1.0 - soh) + 0.8 * (lli ** 1.1))

        # Detect Knee Point via curvature (second derivative maximum)
        d_soh = np.gradient(soh, cycles)
        d2_soh = np.gradient(d_soh, cycles)
        knee_idx = int(np.argmin(d2_soh))  # Maximum drop acceleration
        detected_knee_cycle = int(cycles[knee_idx])

        return {
            "cycles": cycles,
            "soh": soh,
            "capacity_ah": capacity_ah,
            "resistance_ohm": resistance,
            "lli_fraction": lli,
            "lam_fraction": lam,
            "knee_point_cycle": detected_knee_cycle
        }

    def predict_remaining_useful_life(
        self,
        current_cycle: int,
        historical_soh: np.ndarray,
        eol_threshold: float = 0.80
    ) -> Tuple[int, Dict[str, np.ndarray]]:
        """Fits historical trajectory to predict cycles until End of Life (EoL).

        Returns:
            predicted_rul: Cycles remaining until SOH drops below eol_threshold.
            forecast_bounds: 95% confidence bounds for future trajectory.
        """
        cycles_hist = np.arange(1, len(historical_soh) + 1)

        # Fit power law + exponential surrogate: SOH(k) = 1 - a * k^b
        poly = np.polyfit(np.log(cycles_hist), np.log(np.maximum(1e-4, 1.0 - historical_soh)), 1)
        b = poly[0]
        a = np.exp(poly[1])

        # Project forward up to 2000 cycles
        future_cycles = np.arange(current_cycle, current_cycle + 1500)
        projected_soh = np.clip(1.0 - a * (future_cycles ** b), 0.5, 1.0)

        # Confidence bounds (uncertainty expands with time)
        uncertainty = 0.015 * np.sqrt((future_cycles - current_cycle) / 100.0)
        upper_bound = np.clip(projected_soh + uncertainty, 0.0, 1.0)
        lower_bound = np.clip(projected_soh - uncertainty, 0.0, 1.0)

        # Find first cycle below EOL
        eol_indices = np.where(projected_soh <= eol_threshold)[0]
        if len(eol_indices) > 0:
            eol_cycle = int(future_cycles[eol_indices[0]])
            rul = max(0, eol_cycle - current_cycle)
        else:
            rul = len(future_cycles)

        return rul, {
            "future_cycles": future_cycles,
            "mean_soh": projected_soh,
            "upper_bound": upper_bound,
            "lower_bound": lower_bound
        }
