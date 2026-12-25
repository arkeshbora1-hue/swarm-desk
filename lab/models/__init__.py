"""The strategies under test. Contract: lab/CONTRACT.md."""
from .classic import CrossSectionalMomentum, DonchianEnsemble, TimeSeriesMomentum, VolatilityManaged
from .learned import RidgeForecast

REGISTRY = {cls.name: cls for cls in (
    TimeSeriesMomentum, DonchianEnsemble, CrossSectionalMomentum, VolatilityManaged, RidgeForecast)}

# Every variant ever evaluated on market data, including discarded ones, across all batches.
# Append only: the deflated Sharpe ratio needs the true total.
TRIAL_LOG = (
    # Batch 1: one configuration each, parameters fixed before any result was seen.
    "tsmom_12m", "donchian_ensemble", "xsmom_3w", "vol_managed", "ridge_weekly",
)
TRIALS = len(TRIAL_LOG)
