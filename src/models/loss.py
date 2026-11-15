"""Physics-Informed Loss Functions for Battery Digital Twins.

Enforces:
1. Supervised terminal voltage reconstruction
2. Conservation of Charge (Coulomb's Law)
3. Ohmic and Polarization consistency
4. Core-to-surface thermal boundary balance
"""

from typing import Dict, Any, Optional

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class PhysicsInformedBatteryLoss(nn.Module):
        """Composite PINN loss function anchoring neural states to electrochemistry."""

        def __init__(
            self,
            nominal_capacity_ah: float = 5.0,
            lambda_voltage: float = 1.0,
            lambda_coulomb: float = 0.5,
            lambda_ohmic: float = 0.2,
            lambda_thermal: float = 0.1,
            lambda_plating: float = 0.05
        ):
            super().__init__()
            self.q_nom = nominal_capacity_ah
            self.w_v = lambda_voltage
            self.w_coulomb = lambda_coulomb
            self.w_ohmic = lambda_ohmic
            self.w_thermal = lambda_thermal
            self.w_plating = lambda_plating
            self.mse = nn.MSELoss()

        def forward(
            self,
            pred_dict: Dict[str, torch.Tensor],
            true_telemetry: Dict[str, torch.Tensor],
            dt: float = 1.0
        ) -> Dict[str, torch.Tensor]:
            """Calculates combined supervised and physics violation penalties.

            Args:
                pred_dict:
                    - 'soc': Tensor [B, T]
                    - 'v_pred': Tensor [B, T]
                    - 'temp_core': Tensor [B, T]
                    - 'anode_pot': Tensor [B, T]
                    - 'r_dyn': Tensor [B, T]
                true_telemetry:
                    - 'current': Tensor [B, T]
                    - 'voltage': Tensor [B, T]
                    - 'temp_surf': Tensor [B, T]
                    - (optional) 'soc_gt': Tensor [B, T] for supervised pre-training
                dt: time-step between consecutive samples (s)

            Returns:
                Dictionary with 'total_loss', 'loss_voltage', 'loss_coulomb', 'loss_ohmic', 'loss_thermal'
            """
            curr = true_telemetry["current"]
            v_meas = true_telemetry["voltage"]

            soc_pred = pred_dict["soc"]
            v_pred = pred_dict["v_pred"]
            t_core_pred = pred_dict["temp_core"]
            anode_pred = pred_dict["anode_pot"]
            r_dyn_pred = pred_dict.get("r_dyn", torch.zeros_like(curr) + 0.025)

            # 1. Supervised Voltage Reconstruction Loss
            loss_v = self.mse(v_pred, v_meas)

            # 2. Conservation of Charge (Coulomb Counting Constraint)
            # Delta SoC between consecutive steps must match - (I * dt) / (3600 * Q)
            delta_soc_pred = soc_pred[:, 1:] - soc_pred[:, :-1]
            coulomb_expected = - (curr[:, 1:] * dt) / (3600.0 * self.q_nom)
            loss_coulomb = self.mse(delta_soc_pred, coulomb_expected)

            # 3. Ohmic Consistency Constraint
            # V_terminal + I * R should stay within physically bounded bounds
            effective_v_drop = curr * r_dyn_pred
            loss_ohmic = torch.mean(torch.relu(-r_dyn_pred) ** 2)  # Internal resistance must be non-negative

            # 4. Thermal Boundary Law
            # Core temperature must always be >= surface temperature during high-rate discharge
            t_surf_meas = true_telemetry["temp_surf"]
            temp_gradient = t_core_pred - t_surf_meas
            # Penalize unphysical negative gradient when current is high (|I| > 2A)
            high_curr_mask = (torch.abs(curr) > 2.0).float()
            loss_thermal = torch.mean(high_curr_mask * torch.relu(-temp_gradient) ** 2)

            # 5. Plating Risk Regularization
            # Heavily penalize negative anode potential during fast charge
            charge_mask = (curr < -1.0).float()
            loss_plating = torch.mean(charge_mask * torch.relu(-anode_pred) ** 2)

            # Supervised SoC bonus (if ground truth is available)
            loss_soc_sup = torch.tensor(0.0, device=curr.device)
            if "soc_gt" in true_telemetry:
                loss_soc_sup = self.mse(soc_pred, true_telemetry["soc_gt"])

            total_loss = (
                self.w_v * loss_v
                + self.w_coulomb * loss_coulomb
                + self.w_ohmic * loss_ohmic
                + self.w_thermal * loss_thermal
                + self.w_plating * loss_plating
                + loss_soc_sup
            )

            return {
                "total_loss": total_loss,
                "loss_voltage": loss_v,
                "loss_coulomb": loss_coulomb,
                "loss_ohmic": loss_ohmic,
                "loss_thermal": loss_thermal,
                "loss_soc_supervised": loss_soc_sup
            }

else:
    # Fallback placeholder when PyTorch is not yet installed in local environment
    class PhysicsInformedBatteryLoss:
        def __init__(self, *args, **kwargs):
            pass
        def forward(self, *args, **kwargs):
            raise ImportError("PyTorch is required for PhysicsInformedBatteryLoss. Install via pip install torch.")
