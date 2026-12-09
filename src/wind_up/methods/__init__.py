"""Uplift methods: each answers analyses of wind farm facts (see :mod:`wind_up.method`)."""

from wind_up.methods.binned_power_curve import BinnedPowerCurveMethod
from wind_up.methods.toggle_energy_ratio import ToggleEnergyRatioMethod

__all__ = ["BinnedPowerCurveMethod", "ToggleEnergyRatioMethod"]
