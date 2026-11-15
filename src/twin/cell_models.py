"""Cell chemistry definitions and parameter configuration for PhysTwin-BMS."""

from typing import Dict, Any


class CellConfig:
    """Standardized cell chemistry configuration for electrochemical models."""

    # Pre-defined chemistries
    CHEMISTRY_PRESETS: Dict[str, Dict[str, Any]] = {
        "NMC_Chen2020": {
            "name": "LG M50 21700 NMC811/Graphite-Si",
            "chemistry": "NMC",
            "nominal_capacity_ah": 5.0,
            "nominal_voltage_v": 3.65,
            "v_max": 4.20,
            "v_min": 2.50,
            "thermal_mass_j_per_k": 70.0,      # Approximate lumped thermal mass (J/K)
            "convective_heat_transfer_w_k": 5.0, # Convective cooling coefficient
            "r0_nominal_ohm": 0.025,            # Ohmic internal resistance
            "pybamm_parameter_set": "Chen2020"
        },
        "LFP_Prada2013": {
            "name": "A123 26650 LFP/Graphite",
            "chemistry": "LFP",
            "nominal_capacity_ah": 2.3,
            "nominal_voltage_v": 3.20,
            "v_max": 3.60,
            "v_min": 2.00,
            "thermal_mass_j_per_k": 50.0,
            "convective_heat_transfer_w_k": 4.0,
            "r0_nominal_ohm": 0.015,
            "pybamm_parameter_set": "Prada2013"
        }
    }

    @classmethod
    def get_preset(cls, key: str = "NMC_Chen2020") -> Dict[str, Any]:
        """Retrieve cell parameters by preset name."""
        if key not in cls.CHEMISTRY_PRESETS:
            valid_keys = list(cls.CHEMISTRY_PRESETS.keys())
            raise ValueError(f"Unknown cell preset '{key}'. Supported presets: {valid_keys}")
        return cls.CHEMISTRY_PRESETS[key].copy()
