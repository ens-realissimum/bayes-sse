from bayes_sse._utils.matrix_utils import divide_inv, lower_qr_covariance_factor
from bayes_sse.filters._cubature_transform import ThirdDegreeCubatureRule
from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import CovarianceFactor, CrossCovarianceMatrix, Float64Matrix, ObservationBatch, StateBatch, StateVector

from ._ckf_base import CubatureTransformFilter


class SRCKF(CubatureTransformFilter[CovarianceFactor]):
    """
    Square-root third-degree cubature Kalman filter.

    ``estimate`` uses state and noise covariance factors. It computes the
    predicted and updated covariance factors by QR factorization.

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
        return "SR Cubature Kalman Filter (3rd degree)"

    def predict_observation_covariance(
        self,
        model: StateSpaceModel,
        observation_deviations: ObservationBatch,
    ) -> CovarianceFactor:
        return lower_qr_covariance_factor(observation_deviations, model.observation_noise.covariance)

    def correct_state_covariance(
        self,
        filter_gain: Float64Matrix,
        predicted_state_covariance: CovarianceFactor,
        predicted_observation_covariance: CovarianceFactor,
        model: StateSpaceModel,
        state_deviations: StateBatch,
        observation_deviations: ObservationBatch,
    ) -> CovarianceFactor:
        return lower_qr_covariance_factor(
            state_deviations - filter_gain @ observation_deviations,
            filter_gain @ model.observation_noise.covariance,
        )

    def eval_filter_gain(
        self,
        cross_covariance: CrossCovarianceMatrix,
        predicted_observation_covariance: CovarianceFactor,
    ) -> Float64Matrix:
        return divide_inv(
            (divide_inv(cross_covariance, predicted_observation_covariance.T)),
            predicted_observation_covariance,
        )

    def predict_state_covariance(
        self,
        rule: ThirdDegreeCubatureRule,
        model: StateSpaceModel,
        predicted_state_mean: StateVector,
        predicted_cubature_points: StateBatch,
    ) -> CovarianceFactor:
        state_deviations = rule.sqrt_weight * (predicted_cubature_points - predicted_state_mean)
        return lower_qr_covariance_factor(state_deviations, model.state_noise.covariance)

    def eval_cubature_points_offsets(
        self,
        rule: ThirdDegreeCubatureRule,
        covariance: CovarianceFactor,
    ) -> Float64Matrix:
        return rule.radius * covariance
