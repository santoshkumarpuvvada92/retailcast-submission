from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoCES, AutoETS, AutoTheta

from forecast import config


def build_stat_forecast() -> StatsForecast:
    """4 auto-stat models, fit per-series (statsforecast's default = "trained
    locally"). AutoARIMA is the "AutoSARIMAX": it's the only model here that
    consumes the exogenous columns carried in df/X_df -- the other 3 are
    univariate and ignore any extra columns."""
    models = [
        AutoETS(season_length=config.SEASON_LENGTH, alias="AutoETS"),
        AutoCES(season_length=config.SEASON_LENGTH, alias="AutoCES"),
        AutoTheta(season_length=config.SEASON_LENGTH, alias="AutoTheta"),
        AutoARIMA(season_length=config.SEASON_LENGTH, alias="AutoSARIMAX"),
    ]
    return StatsForecast(models=models, freq="D", n_jobs=-1)


def stat_train_columns() -> list:
    return ["unique_id", "ds", "y"] + config.ARIMA_EXOG_COLS


def stat_exog_columns() -> list:
    return ["unique_id", "ds"] + config.ARIMA_EXOG_COLS
