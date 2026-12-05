from dataclasses import dataclass
from functools import lru_cache
from math import isinf, isnan, sqrt

from bayes_sse.inference.gssm import StateSpaceModel


@dataclass(frozen=True, slots=True, kw_only=True)
class CDWeights:
    """Sigma-point mean weights and square roots of the two covariance weights."""

    state_central: float
    observation_central: float
    non_central: float
    first_difference_scale: float
    second_difference_scale: float


@lru_cache
def make_cd_weights(
    scale_factor: float,
    gssm: StateSpaceModel,
) -> CDWeights:
    """Return weights for the separately augmented state and observation steps."""

    if isinf(scale_factor) or isnan(scale_factor) or scale_factor < 1:
        raise ValueError("The central difference transform requires a finite scale_factor >= 1")

    scale_squared = scale_factor**2

    state_augmented_dim = gssm.state_dim + gssm.state_noise_dim
    observation_augmented_dim = gssm.state_dim + gssm.observation_noise_dim

    return CDWeights(
        state_central=1 - state_augmented_dim / scale_squared,
        observation_central=1 - observation_augmented_dim / scale_squared,
        non_central=1 / (2 * scale_squared),
        first_difference_scale=1 / (2 * scale_factor),
        second_difference_scale=sqrt(scale_squared - 1) / (2 * scale_squared),
    )
