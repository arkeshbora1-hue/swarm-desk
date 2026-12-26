"""The strategies under test. Contract: lab/CONTRACT.md."""
from .classic import CrossSectionalMomentum, DonchianEnsemble, TimeSeriesMomentum, VolatilityManaged
from .ddnm import DependenceNetwork
from .firm_ml import LinearMomentumNetwork, RandomFeatureTiming
from .firm_trend import BlendedMomentum, CfmTrend, MacdTrend
from .learned import RidgeForecast

REGISTRY = {cls.name: cls for cls in (
    TimeSeriesMomentum, DonchianEnsemble, CrossSectionalMomentum, VolatilityManaged, RidgeForecast,
    BlendedMomentum, MacdTrend, DependenceNetwork, RandomFeatureTiming, LinearMomentumNetwork, CfmTrend)}

# Every variant ever evaluated on market data, including discarded ones, across all batches.
# Append only: the deflated Sharpe ratio needs the true total.
TRIAL_LOG = (
    # Batch 1: one configuration each, parameters fixed before any result was seen.
    "tsmom_12m", "donchian_ensemble", "xsmom_3w", "vol_managed", "ridge_weekly",
    # Batch 2, from trading firms' papers: again one configuration each, fixed beforehand.
    "aqr_tsmom_1_3_12m", "ahl_macd", "ddnm", "voc_rff_ridge", "dmn_linear_sharpe", "cfm_trend_5m",
)
TRIALS = len(TRIAL_LOG)
