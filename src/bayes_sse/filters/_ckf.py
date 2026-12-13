import numpy as np

from bayes_sse._utils.matrix_utils import svd_sqrt
from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import CovarianceMatrix, CrossCovarianceMatrix, Float64Matrix, ObservationBatch, StateBatch, StateVector

from ._ckf_base import CubatureTransformFilter
from ._cubature_transform import ThirdDegreeCubatureRule


class CKF(CubatureTransformFilter[CovarianceMatrix]):
    """
    Third-degree cubature Kalman filter for a nonlinear state-space model.

    ``estimate`` propagates equally weighted cubature points through
    ``model.transition_func`` and ``model.observation_func`` to estimate the
    state and observation moments.

    The state-space equations for a single step are::

        x(k) = f(x(k-1), v(k-1), u1(k-1))
        z(k) = h(x(k), n(k), u2(k))

    Here ``f`` and ``h`` are the model's ``transition_func`` and ``observation_func``.
    The noises are ``v`` and ``n``. The controls ``u1`` and ``u2`` are
    ``transition_input`` and ``observation_input``, respectively.
    """

    def __init__(self):
        super().__init__()

    def __str__(self) -> str:
        return "Cubature Kalman Filter (3rd degree)"

    def predict_observation_covariance(
        self,
        model: StateSpaceModel,
        observation_deviations: ObservationBatch,
    ) -> CovarianceMatrix:
        return CovarianceMatrix(observation_deviations @ observation_deviations.T + model.observation_noise.covariance)

    def predict_state_covariance(
        self,
        rule: ThirdDegreeCubatureRule,
        model: StateSpaceModel,
        predicted_state_mean: StateVector,
        predicted_cubature_points: StateBatch,
    ) -> CovarianceMatrix:
        state_deviations = rule.sqrt_weight * (predicted_cubature_points - predicted_state_mean)
        return CovarianceMatrix(state_deviations @ state_deviations.T + model.state_noise.covariance)

    def correct_state_covariance(
        self,
        filter_gain: Float64Matrix,
        predicted_state_covariance: CovarianceMatrix,
        predicted_observation_covariance: CovarianceMatrix,
        model: StateSpaceModel,
        state_deviations: StateBatch,
        observation_deviations: ObservationBatch,
    ) -> CovarianceMatrix:
        return CovarianceMatrix(predicted_state_covariance - filter_gain @ predicted_observation_covariance @ filter_gain.T)

    def eval_filter_gain(
        self,
        cross_covariance: CrossCovarianceMatrix,
        predicted_observation_covariance: CovarianceMatrix,
    ) -> Float64Matrix:
        return cross_covariance @ np.linalg.pinv(predicted_observation_covariance)

    def eval_cubature_points_offsets(
        self,
        rule: ThirdDegreeCubatureRule,
        covariance: CovarianceMatrix,
    ) -> Float64Matrix:
        return rule.radius * svd_sqrt(covariance)
