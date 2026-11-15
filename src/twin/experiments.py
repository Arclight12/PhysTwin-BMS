"""Drive cycles and experiment protocol generators for battery digital twins."""

import numpy as np
from typing import Tuple, Dict, Any


def generate_synthetic_wltp(duration_s: int = 1800, dt: float = 1.0, max_c_rate: float = 2.5) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic WLTP-like dynamic discharge current profile.

    Args:
        duration_s: Total profile duration in seconds (standard WLTP is ~1800s).
        dt: Time-step resolution in seconds.
        max_c_rate: Peak discharge C-rate.

    Returns:
        time_array: Array of time points (seconds).
        current_array: Current in Amperes (positive for discharge, negative for regenerative braking).
    """
    num_steps = int(duration_s / dt)
    time_array = np.linspace(0, duration_s, num_steps)

    # Synthesize multi-phase velocity profile: Low, Medium, High, Extra-High
    phase_factor = np.sin(2 * np.pi * time_array / 600) ** 2
    noise = np.random.normal(0, 0.15, num_steps)
    accel_bursts = np.clip(np.sin(2 * np.pi * time_array / 45) + noise, -0.4, 1.0)

    # Combine to produce dynamic C-rates with occasional regenerative braking (negative current)
    normalized_c_rate = (accel_bursts * (0.3 + 0.7 * phase_factor)) * max_c_rate
    return time_array, normalized_c_rate


def generate_pulsed_fast_charge(duration_s: int = 2400, dt: float = 1.0, charge_c_rate: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a pulsed fast-charging protocol (negative current indicates charging).

    Args:
        duration_s: Total duration in seconds.
        dt: Time-step in seconds.
        charge_c_rate: Continuous charge C-rate.

    Returns:
        time_array, current_array in Amperes (negative for charge).
    """
    num_steps = int(duration_s / dt)
    time_array = np.linspace(0, duration_s, num_steps)
    current = np.zeros(num_steps)

    # CC phase up to 70% of duration, then stepped taper
    t_switch = 0.65 * duration_s
    for i, t in enumerate(time_array):
        if t < t_switch:
            # Pulsed injection: 20s charge, 2s rest relaxation
            if (t % 22) < 20:
                current[i] = -charge_c_rate
            else:
                current[i] = 0.0
        else:
            # Tapering phase
            taper_factor = max(0.1, 1.0 - (t - t_switch) / (duration_s - t_switch))
            current[i] = -charge_c_rate * taper_factor

    return time_array, current


def build_pybamm_experiment_protocol(charge_c: float = 1.0, cutoff_v: float = 4.2, rest_s: int = 600, discharge_c: float = 1.0, min_v: float = 2.5):
    """Build a standard PyBaMM Experiment specification."""
    try:
        import pybamm
        experiment_steps = [
            f"Charge at {charge_c}C until {cutoff_v}V",
            f"Hold at {cutoff_v}V until C/20",
            f"Rest for {rest_s} seconds",
            f"Discharge at {discharge_c}C until {min_v}V",
            f"Rest for {rest_s} seconds"
        ]
        return pybamm.Experiment(experiment_steps)
    except ImportError:
        return None
