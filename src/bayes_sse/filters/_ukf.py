from typing import cast

import numpy as np
from scipy.linalg import block_diag

from bayes_sse._utils.matrix_utils import divide_inv
from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import (
    CovarianceMatrix,
    CrossCovarianceMatrix,
    Float64Matrix,
    ObservationBatch,
    StateBatch,
)

from ._ukf_base import UnscentedTransformFilter
from ._unscented_transform import UTWeights


class UKF(UnscentedTransformFilter[CovarianceMatrix]):
    """
    Unscented Kalman filter for a nonlinear state-space model.

    The sigma points include the state, process noise, and observation noise.
    ``estimate`` propagates them through ``model.transition_func`` and
    ``model.observation_func``.

    The state-space equations for a single step are::

        x(k) = f(x(k-1), v(k-1), u1(k-1))
        z(k) = h(x(k), n(k), u2(k))

    Here ``f`` and ``h`` are the model's ``transition_func`` and ``observation_func``.
    The noises are ``v`` and ``n``. The controls ``u1`` and ``u2`` are
    ``transition_input`` and ``observation_input``, respectively.

    :param alpha: Primary scaling parameter of the unscented transform.
    :param beta: Correction to the central covariance weight.
    :param kappa: Secondary scaling parameter of the unscented transform.
    """

    def __init__(self, alpha: float, beta: float, kappa: float):
        super().__init__(alpha, beta, kappa)

    def __str__(self) -> str:
        return f"UKF: alpha: {self._alpha}; beta: {self._beta}; kappa: {self._kappa}"

    def predict_observation_covariance(
        self,
        model: StateSpaceModel,
        weights: UTWeights,
        observation_deviations: ObservationBatch,
    ) -> CovarianceMatrix:
        central = observation_deviations[:, :1]
        others = observation_deviations[:, 1:]
        return CovarianceMatrix(weights.central_covariance * (central @ central.T) + weights.non_central * (others @ others.T))

    def predict_state_covariance(
        self,
        weights: UTWeights,
        state_deviations: StateBatch,
    ) -> CovarianceMatrix:
        central = state_deviations[:, :1]
        others = state_deviations[:, 1:]
        return CovarianceMatrix(weights.central_covariance * (central @ central.T) + weights.non_central * (others @ others.T))

    def correct_state_covariance(
        self,
        filter_gain: Float64Matrix,
        predicted_state_covariance: CovarianceMatrix,
        predicted_observation_covariance: CovarianceMatrix,
        model: StateSpaceModel,
    ) -> CovarianceMatrix:
        return CovarianceMatrix(predicted_state_covariance - filter_gain @ predicted_observation_covariance @ filter_gain.T)

    def eval_filter_gain(
        self,
        cross_covariance: CrossCovarianceMatrix,
        predicted_observation_covariance: CovarianceMatrix,
    ) -> Float64Matrix:
        return divide_inv(cross_covariance, predicted_observation_covariance)

    def eval_sigma_points_offset(
        self,
        state_covariance: CovarianceMatrix,
        model: StateSpaceModel,
    ) -> Float64Matrix:
        return cast(
            Float64Matrix,
            block_diag(
                np.linalg.cholesky(state_covariance),
                np.linalg.cholesky(model.state_noise.covariance),
                np.linalg.cholesky(model.observation_noise.covariance),
            ),
        )
