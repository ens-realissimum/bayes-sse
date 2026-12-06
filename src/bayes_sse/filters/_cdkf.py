from typing import cast

import numpy as np
from scipy.linalg import block_diag

from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import (
    CovarianceFactor,
    CovarianceMatrix,
    Float64Matrix,
)

from ._cdkf_base import CentralDifferenceTransformFilter


class CDKF(CentralDifferenceTransformFilter[CovarianceMatrix]):
    """
    Central difference Kalman filter for a nonlinear state-space model.

    ``estimate`` propagates symmetric sigma points through
    ``model.transition_func`` and ``model.observation_func`` and uses their
    central differences to update the state and its covariance.

    The state-space equations for a single step are::

        x(k) = f(x(k-1), v(k-1), u1(k-1))
        z(k) = h(x(k), n(k), u2(k))

    Here ``f`` and ``h`` are the model's ``transition_func`` and ``observation_func``.
    The noises are ``v`` and ``n``. The controls ``u1`` and ``u2`` are
    ``transition_input`` and ``observation_input``, respectively.

    :param scale_factor: Step size used to generate symmetric sigma points.
    """

    def __init__(self, scale_factor: float):
        super().__init__(scale_factor)

    def __str__(self) -> str:
        return f"CDKF. scale factor: {self._scale_factor}"

    def correct_state_covariance(
        self,
        lower_covariance_factor: CovarianceFactor,
    ) -> CovarianceMatrix:
        return CovarianceMatrix(lower_covariance_factor @ lower_covariance_factor.T)

    def eval_observation_sigma_points_offsets(
        self,
        model: StateSpaceModel,
        lower_covariance_factor: CovarianceFactor,
    ) -> Float64Matrix:
        observation_noise_sqrt_covariane = np.linalg.cholesky(model.observation_noise.covariance)
        return cast(
            Float64Matrix,
            block_diag(lower_covariance_factor, observation_noise_sqrt_covariane),
        )

    def eval_state_sigma_points_offsets(
        self,
        model: StateSpaceModel,
        state_covariance: CovarianceMatrix,
    ) -> Float64Matrix:
        state_noise_covariance_factor = cast(CovarianceFactor, np.linalg.cholesky(model.state_noise.covariance))
        state_covariance_factor = cast(CovarianceFactor, np.linalg.cholesky(state_covariance))
        return cast(
            Float64Matrix,
            block_diag(state_covariance_factor, state_noise_covariance_factor),
        )
