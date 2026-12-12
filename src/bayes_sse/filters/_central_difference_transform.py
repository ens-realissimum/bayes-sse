from dataclasses import dataclass
from functools import lru_cache
from math import isinf, isnan, sqrt

from bayes_sse.inference.gssm import StateSpaceModel


@dataclass(frozen=True, slots=True, kw_only=True)
class CDKFWeights:
    """Sigma-point mean weights and square roots of the two covariance weights."""

    state_weights: CDWeights
    observation_weights: CDWeights


@dataclass(frozen=True, slots=True, kw_only=True)
class CDWeights:
    central: float
    non_central: float
    first_difference_scale: float
    second_difference_scale: float


def make_cdkf_weights(
    scale_factor: float,
    gssm: StateSpaceModel,
) -> CDKFWeights:
    return _make_cdkf_weights(scale_factor, gssm.state_dim, gssm.state_noise_dim, gssm.observation_noise_dim)


@lru_cache
def _make_cdkf_weights(
    scale_factor: float,
    state_dim: int,
    state_noise_dim: int,
    observation_noise_dim: int,
) -> CDKFWeights:
    """Return weights for the separately augmented state and observation steps."""

    if isinf(scale_factor) or isnan(scale_factor) or scale_factor < 1:
        raise ValueError("The central difference transform requires a finite scale_factor >= 1")

    scale_squared = scale_factor**2

    state_augmented_dim = state_dim + state_noise_dim
    observation_augmented_dim = state_dim + observation_noise_dim

    first_difference_scale = 1 / (2 * scale_factor)
    second_difference_scale = sqrt(scale_squared - 1) / (2 * scale_squared)
    non_central = 1 / (2 * scale_squared)

    return CDKFWeights(
        state_weights=CDWeights(
            central=1 - state_augmented_dim / scale_squared,
            non_central=non_central,
            first_difference_scale=first_difference_scale,
            second_difference_scale=second_difference_scale,
        ),
        observation_weights=CDWeights(
            central=1 - observation_augmented_dim / scale_squared,
            non_central=non_central,
            first_difference_scale=first_difference_scale,
            second_difference_scale=second_difference_scale,
        ),
    )
