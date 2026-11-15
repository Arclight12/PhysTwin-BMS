"""Unit tests and sanity checks for PhysTwin-BMS modules."""

import unittest
import numpy as np
from src.twin.cell_models import CellConfig
from src.twin.experiments import generate_synthetic_wltp, generate_pulsed_fast_charge
from src.twin.simulator import BatteryTwinSimulator
from src.models.health_model import HealthPrognosticModel
from src.online.observer import DualAdaptiveObserver
from src.online.what_if import PredictiveSafetyEvaluator
from src.utils.metrics import compute_estimation_metrics


class TestPhysTwinBMS(unittest.TestCase):

    def test_cell_config(self):
        cfg = CellConfig.get_preset("NMC_Chen2020")
        self.assertEqual(cfg["chemistry"], "NMC")
        self.assertEqual(cfg["nominal_capacity_ah"], 5.0)
        self.assertTrue(cfg["v_max"] > cfg["v_min"])

    def test_wltp_generator(self):
        time_s, current_a = generate_synthetic_wltp(duration_s=60, dt=1.0)
        self.assertEqual(len(time_s), 60)
        self.assertEqual(len(current_a), 60)

    def test_simulator_physics(self):
        twin = BatteryTwinSimulator(preset_key="NMC_Chen2020", ambient_temp_c=25.0)
        time_s = np.linspace(0, 120, 120)
        current_a = np.ones(120) * 2.5  # 2.5A discharge (C/2)

        df = twin.run_simulation(time_s, current_a, initial_soc=1.0, initial_soh=1.0, use_pybamm_if_available=False)

        # Check required columns
        for col in ["time_s", "current_a", "voltage_v", "temp_surface_c", "soc", "soh", "temp_core_c", "anode_potential_v"]:
            self.assertIn(col, df.columns)

        # Physics constraints check
        self.assertTrue((df["soc"] >= 0.0).all() and (df["soc"] <= 1.0).all())
        self.assertTrue(df["soc"].iloc[-1] < df["soc"].iloc[0])  # Discharge decreases SoC
        self.assertTrue(df["temp_core_c"].iloc[-1] >= df["temp_surface_c"].iloc[-1])  # Core is warmer than surface under load

    def test_health_prognosis_and_knee(self):
        health_model = HealthPrognosticModel(nominal_capacity_ah=5.0)
        deg = health_model.simulate_degradation_trajectory(total_cycles=500, knee_acceleration_cycle=350)

        self.assertEqual(len(deg["cycles"]), 500)
        self.assertTrue(deg["soh"][-1] < deg["soh"][0])
        self.assertTrue(deg["knee_point_cycle"] > 0)

    def test_online_observer(self):
        observer = DualAdaptiveObserver(nominal_capacity_ah=5.0)
        step_res = observer.step(current_a=2.0, voltage_v=3.85, dt=1.0)

        self.assertIn("soc", step_res)
        self.assertIn("r0_estimated", step_res)
        self.assertTrue(0.0 <= step_res["soc"] <= 1.0)
        self.assertTrue(step_res["r0_estimated"] > 0.0)

    def test_what_if_safety_evaluator(self):
        evaluator = PredictiveSafetyEvaluator(nominal_capacity_ah=5.0)
        # Moderate 1C charge at 25°C should be safe
        res_safe = evaluator.evaluate_charging_protocol(
            current_soc=0.20,
            current_temp_c=25.0,
            current_r0_ohm=0.025,
            target_charge_c_rate=1.0,
            duration_s=300
        )
        self.assertTrue(res_safe["safe_to_proceed"])
        self.assertFalse(res_safe["lithium_plating_risk"])


if __name__ == "__main__":
    unittest.main()
