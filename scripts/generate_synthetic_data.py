"""CLI script to stimulate the Battery Digital Twin and generate synthetic dataset."""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import numpy as np
import pandas as pd
from src.twin.simulator import BatteryTwinSimulator
from src.twin.experiments import generate_synthetic_wltp, generate_pulsed_fast_charge


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic battery digital twin telemetry and internal states.")
    parser.add_argument("--profile", type=str, default="wltp", choices=["wltp", "pulsed_charge"], help="Drive cycle profile")
    parser.add_argument("--duration", type=int, default=1800, help="Profile duration in seconds")
    parser.add_argument("--dt", type=float, default=1.0, help="Time step in seconds")
    parser.add_argument("--initial-soc", type=float, default=0.90, help="Initial State of Charge (0-1)")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[*] Stimulating Battery Digital Twin with profile: {args.profile.upper()} ({args.duration}s)...")

    # Generate current stimulus
    if args.profile == "wltp":
        time_s, current_a = generate_synthetic_wltp(duration_s=args.duration, dt=args.dt)
    else:
        time_s, current_a = generate_pulsed_fast_charge(duration_s=args.duration, dt=args.dt)

    # Initialize and execute twin simulation
    twin = BatteryTwinSimulator(preset_key="NMC_Chen2020", ambient_temp_c=25.0)
    df = twin.run_simulation(
        time_s=time_s,
        current_a=current_a,
        initial_soc=args.initial_soc,
        initial_soh=1.0,
        use_pybamm_if_available=False  # Fast, robust simulation engine
    )

    output_csv = os.path.join(args.output_dir, f"twin_{args.profile}_simulation.csv")
    df.to_csv(output_csv, index=False)

    print(f"[+] Simulation complete. Saved {len(df)} samples to {output_csv}")
    print(f"    - Ending SoC: {df['soc'].iloc[-1]*100:.2f}%")
    print(f"    - Peak Core Temp: {df['temp_core_c'].max():.2f}°C (Surface: {df['temp_surface_c'].max():.2f}°C)")
    print(f"    - Min Anode Potential: {df['anode_potential_v'].min()*1000:.1f} mV")
    if df['anode_potential_v'].min() < 0:
        print("    [!] WARNING: Lithium plating threshold breached (< 0 mV) during simulation!")
    else:
        print("    [✓] Anode potential maintained safe margin above 0 mV.")


if __name__ == "__main__":
    main()
