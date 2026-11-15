"""Visualization routines for Battery Digital Twin states, telemetry, and degradation."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any


def plot_digital_twin_telemetry(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plots multi-panel overview comparing measured telemetry and reconstructed internal dynamics."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)

    time_m = df["time_s"] / 60.0  # Minutes

    # 1. Current Profile
    axes[0].plot(time_m, df["current_a"], color="#2b5c8f", lw=1.5, label="Current I(t)")
    axes[0].set_ylabel("Current [A]")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right")
    axes[0].set_title("Digital Twin Dynamic State Tracking", fontsize=13, fontweight="bold")

    # 2. Terminal Voltage & SoC
    ax2_twin = axes[1].twinx()
    l1 = axes[1].plot(time_m, df["voltage_v"], color="#d95f02", lw=1.5, label="Voltage V(t)")
    l2 = ax2_twin.plot(time_m, df["soc"] * 100, color="#7570b3", lw=1.5, linestyle="--", label="SoC [%]")
    axes[1].set_ylabel("Voltage [V]")
    ax2_twin.set_ylabel("SoC [%]")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    axes[1].legend(lines, labels, loc="lower left")

    # 3. Two-State Thermal Model (Surface vs Core)
    axes[2].plot(time_m, df["temp_surface_c"], color="#1b9e77", lw=1.5, label="Surface Temp (Meas)")
    axes[2].plot(time_m, df["temp_core_c"], color="#e7298a", lw=1.5, linestyle="--", label="Core Temp (Unmeasured Twin)")
    axes[2].set_ylabel("Temp [°C]")
    axes[2].grid(True, linestyle="--", alpha=0.5)
    axes[2].legend(loc="upper left")

    # 4. Anode Overpotential (Plating Risk Margin)
    axes[3].plot(time_m, df["anode_potential_v"] * 1000, color="#66a61e", lw=1.5, label="Anode Potential η_neg")
    axes[3].axhline(0.0, color="red", linestyle=":", lw=1.8, label="Plating Boundary (0 mV)")
    axes[3].fill_between(time_m, df["anode_potential_v"] * 1000, 0, where=(df["anode_potential_v"] < 0), color="red", alpha=0.3)
    axes[3].set_ylabel("Anode Pot [mV]")
    axes[3].set_xlabel("Time [minutes]")
    axes[3].grid(True, linestyle="--", alpha=0.5)
    axes[3].legend(loc="lower right")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300)
    return fig


def plot_longterm_degradation(
    deg_data: Dict[str, np.ndarray],
    forecast_data: Optional[Dict[str, np.ndarray]] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plots multi-cycle capacity fade, knee-point, and RUL forecast bounds."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    cycles = deg_data["cycles"]
    soh = deg_data["soh"] * 100
    knee_cycle = deg_data["knee_point_cycle"]

    # Panel 1: SOH and Knee-point
    axes[0].plot(cycles, soh, color="#1f77b4", lw=2.0, label="True Capacity Retention (SOH)")
    axes[0].axvline(knee_cycle, color="#d62728", linestyle="--", lw=1.8, label=f"Detected Knee Point (Cycle {knee_cycle})")
    axes[0].axhline(80.0, color="gray", linestyle=":", lw=1.5, label="EoL Threshold (80%)")

    if forecast_data is not None:
        f_cycles = forecast_data["future_cycles"]
        f_mean = forecast_data["mean_soh"] * 100
        f_upper = forecast_data["upper_bound"] * 100
        f_lower = forecast_data["lower_bound"] * 100
        axes[0].plot(f_cycles, f_mean, color="#ff7f0e", linestyle="-.", lw=1.8, label="Forecast Mean SOH")
        axes[0].fill_between(f_cycles, f_lower, f_upper, color="#ff7f0e", alpha=0.2, label="95% Confidence Interval")

    axes[0].set_ylabel("Capacity Retention [%]")
    axes[0].set_title("Long-Term Health Prognostics & Non-Linear Knee-Point Forecasting", fontsize=13, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower left")

    # Panel 2: Resistance & Mechanistic Modes (LLI & LAM)
    ax2_twin = axes[1].twinx()
    l1 = axes[1].plot(cycles, deg_data["resistance_ohm"] * 1000, color="#9467bd", lw=1.8, label="Ohmic Resistance R0 [mΩ]")
    l2 = ax2_twin.plot(cycles, deg_data["lli_fraction"] * 100, color="#8c564b", lw=1.5, linestyle="--", label="Loss of Li Inventory (LLI) [%]")
    l3 = ax2_twin.plot(cycles, deg_data["lam_fraction"] * 100, color="#e377c2", lw=1.5, linestyle=":", label="Loss of Active Material (LAM) [%]")

    axes[1].set_ylabel("Resistance [mΩ]")
    ax2_twin.set_ylabel("Degradation Mode Fraction [%]")
    axes[1].set_xlabel("Cycle Number")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    axes[1].legend(lines, labels, loc="upper left")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=300)
    return fig
