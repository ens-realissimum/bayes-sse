from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True, slots=True, kw_only=True)
class UTWeights:
    central_mean: float
    central_covariance: float
    non_central: float


@lru_cache
def make_ut_weights(
    augmented_dim: int,
    alpha: float,
    beta: float,
    kappa: float,
) -> UTWeights:
    scale_squared = alpha**2 * (augmented_dim + kappa)
    if scale_squared <= 0:
        raise ValueError("UT Transofrm requires n + lambda > 0")

    central_mean = (scale_squared - augmented_dim) / scale_squared
    return UTWeights(
        central_mean=central_mean,
        central_covariance=central_mean + (1 - alpha**2) + beta,
        non_central=0.5 / scale_squared,
    )
