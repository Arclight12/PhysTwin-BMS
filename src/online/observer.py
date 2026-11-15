"""Online Digital Twin Observer & State-Parameter Synchronizer.

Runs in real-time alongside streaming telemetry to recursively track SoC
and adapt to aging parameters (R0 growth, capacity drift).
"""

import numpy as np
from typing import Dict, Any, Tuple
from src.twin.simulator import compute_nmc_ocv


class DualAdaptiveObserver:
    """Coupled Dual Extended Kalman Filter (DEKF) for joint SoC and parameter tracking."""

    def __init__(self, nominal_capacity_ah: float = 5.0, initial_r0_ohm: float = 0.025):
        self.q_nom = nominal_capacity_ah
        self.r0 = initial_r0_ohm
        self.r1 = 0.015
        self.c1 = 1500.0  # Polarization capacitance (Farads)
        self.tau = self.r1 * self.c1

        # State vector x = [SoC, V_pol]
        self.x = np.array([1.0, 0.0])
        # State covariance P_x
        self.P_x = np.diag([1e-4, 1e-4])
        # Parameter state theta = R0 scalar
        self.theta = float(self.r0)
        self.P_theta = 1e-5

        # Process & Measurement noise covariances
        self.Q_x = np.diag([1e-6, 1e-5])
        self.R_meas = 1e-3  # Voltage sensor variance (30mV std)
        self.Q_theta = 1e-8

    def step(self, current_a: float, voltage_v: float, dt: float = 1.0) -> Dict[str, float]:
        """Process one telemetry step and update synchronized twin state.

        Args:
            current_a: Measured current (A, positive = discharge).
            voltage_v: Measured terminal voltage (V).
            dt: Time elapsed since last sample (s).

        Returns:
            Dictionary with synchronized 'soc', 'v_pol', 'r0_estimated', 'voltage_innovation'
        """
        # --- 1. State Time Update (Prediction) ---
        soc_prev, v_pol_prev = self.x[0], self.x[1]

        # Coulomb count state transition
        soc_pred = np.clip(soc_prev - (current_a * dt) / (3600.0 * self.q_nom), 0.0, 1.0)
        # Polarization RC filter discretization: exp(-dt/tau)
        alpha = np.exp(-dt / self.tau)
        v_pol_pred = alpha * v_pol_prev + self.r1 * (1.0 - alpha) * current_a

        x_pred = np.array([soc_pred, v_pol_pred])
        F_x = np.array([[1.0, 0.0], [0.0, alpha]])
        P_x_pred = F_x @ self.P_x @ F_x.T + self.Q_x

        # --- 2. State Measurement Update ---
        ocv_pred = compute_nmc_ocv(np.array([soc_pred]))[0]
        v_terminal_pred = ocv_pred - current_a * self.theta - v_pol_pred

        # Measurement Jacobian H_x = [dOCV/dSoC, -1]
        eps = 1e-3
        docv_dsoc = (compute_nmc_ocv(np.array([soc_pred + eps]))[0] - compute_nmc_ocv(np.array([soc_pred - eps]))[0]) / (2 * eps)
        H_x = np.array([docv_dsoc, -1.0])

        # Innovation
        innovation = float(voltage_v - v_terminal_pred)
        S = float(H_x @ P_x_pred @ H_x.T + self.R_meas)
        K_x = (P_x_pred @ H_x.T) / S

        self.x = x_pred + K_x * innovation
        self.x[0] = np.clip(self.x[0], 0.0, 1.0)
        self.P_x = (np.eye(2) - np.outer(K_x, H_x)) @ P_x_pred

        # --- 3. Parameter Update (R0 tracking) ---
        H_theta = -float(current_a)
        P_theta_pred = self.P_theta + self.Q_theta
        S_theta = H_theta * P_theta_pred * H_theta + self.R_meas
        K_theta = (P_theta_pred * H_theta) / S_theta

        self.theta = float(self.theta + K_theta * innovation)
        self.theta = float(np.clip(self.theta, 0.005, 0.15))  # Enforce realistic bounds
        self.P_theta = float((1.0 - K_theta * H_theta) * P_theta_pred)

        return {
            "soc": float(self.x[0]),
            "v_pol": float(self.x[1]),
            "r0_estimated": float(self.theta),
            "voltage_pred": float(v_terminal_pred),
            "voltage_innovation": float(innovation)
        }
