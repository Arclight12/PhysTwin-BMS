"""CLI script to evaluate long-term health prognosis, knee-points, and what-if safety."""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import numpy as np
import pandas as pd
from src.models.health_model import HealthPrognosticModel
from src.online.what_if import PredictiveSafetyEvaluator
from src.utils.plotting import plot_longterm_degradation, plot_digital_twin_telemetry


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-cycle degradation and predictive digital twin safety.")
    parser.add_argument("--total-cycles", type=int, default=1200, help="Total cycles to simulate")
    parser.add_argument("--knee-cycle", type=int, default=780, help="Nominal knee point trigger cycle")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[*] Simulating Multi-Cycle Degradation ({args.total_cycles} cycles)...")

    # 1. Long-Term Degradation & Knee Point Detection
    health_model = HealthPrognosticModel(nominal_capacity_ah=5.0, nominal_r0_ohm=0.025)
    deg_results = health_model.simulate_degradation_trajectory(
        total_cycles=args.total_cycles,
        avg_c_rate=1.2,
        avg_ambient_temp_c=28.0,
        depth_of_discharge=0.85,
        knee_acceleration_cycle=args.knee_cycle
    )

    detected_knee = deg_results["knee_point_cycle"]
    print(f"[+] Degradation simulation complete:")
    print(f"    - Detected Knee Point: Cycle {detected_knee}")
    print(f"    - Final Capacity: {deg_results['capacity_ah'][-1]:.2f} Ah (Retention: {deg_results['soh'][-1]*100:.1f}%)")
    print(f"    - Final Internal Resistance: {deg_results['resistance_ohm'][-1]*1000:.1f} mΩ")

    # 2. RUL Forecasting from Cycle 500
    rul, forecast_bounds = health_model.predict_remaining_useful_life(
        current_cycle=500,
        historical_soh=deg_results["soh"][:500],
        eol_threshold=0.80
    )
    print(f"[+] RUL Forecast at Cycle 500: {rul} cycles remaining to 80% EoL.")

    # 3. Generate Plot
    plot_file = os.path.join(args.output_dir, "longterm_degradation.png")
    plot_longterm_degradation(deg_results, forecast_data=forecast_bounds, save_path=plot_file)
    print(f"[+] Plot saved to: {plot_file}")

    # 4. What-If Predictive Fast-Charging Risk Evaluation
    print("\n[*] Running Forward Predictive 'What-If' Simulation:")
    evaluator = PredictiveSafetyEvaluator(nominal_capacity_ah=5.0)
    
    # Scenario A: 2.5C Fast charge in mild weather (25°C)
    res_mild = evaluator.evaluate_charging_protocol(
        current_soc=0.20,
        current_temp_c=25.0,
        current_r0_ohm=deg_results["resistance_ohm"][500],
        target_charge_c_rate=2.5,
        duration_s=900
    )
    print(f"    Scenario A (25°C, 2.5C Fast Charge): Safe = {res_mild['safe_to_proceed']} | Plating Risk = {res_mild['lithium_plating_risk']} | Peak Core Temp = {res_mild['peak_core_temp_c']:.1f}°C")

    # Scenario B: 2.5C Fast charge in cold weather (2°C)
    res_cold = evaluator.evaluate_charging_protocol(
        current_soc=0.20,
        current_temp_c=2.0,
        current_r0_ohm=deg_results["resistance_ohm"][500],
        target_charge_c_rate=2.5,
        duration_s=900
    )
    print(f"    Scenario B (2°C Cold, 2.5C Charge):  Safe = {res_cold['safe_to_proceed']} | Plating Risk = {res_cold['lithium_plating_risk']} (Onset: {res_cold['plating_onset_time_s']}s) | Recommended Safe C-Rate = {res_cold['recommended_safe_c_rate']}C")


if __name__ == "__main__":
    main()
