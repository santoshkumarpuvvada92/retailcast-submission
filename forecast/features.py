from mlforecast.lag_transforms import SeasonalRollingMean

from forecast import config

# "4-point rolling mean with period 7" = average of lag7, lag14, lag21, lag28.
# Verified empirically: SeasonalRollingMean's season_length/window_size apply
# ON TOP OF the dict key's base lag, so keying it at 1 gives
# mean(lag1,lag8,lag15,lag22) -- wrong. Keying it at 7 gives
# mean(lag7,lag14,lag21,lag28) -- the feature the user asked for.
LAG_TRANSFORMS = {7: [SeasonalRollingMean(season_length=config.SEASON_LENGTH, window_size=4)]}

MLFORECAST_KWARGS = dict(
    freq="D",
    lags=config.LAGS,
    lag_transforms=LAG_TRANSFORMS,
)
