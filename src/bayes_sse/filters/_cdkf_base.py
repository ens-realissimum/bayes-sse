from abc import abstractmethod

import numpy as np

from bayes_sse._utils.matrix_utils import (
    divide_inv,
    generate_symmetric_sigma_points,
    lower_qr_covariance_factor,
)
from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import (
    ControlVector,
    CovarianceFactor,
    CovarianceMatrix,
    Float64Matrix,
    Float64Vector,
    ObservationVector,
    StateVector,
)

from ._base import KalmanFilterResult, KalmanFilterState, LocalApproximationKalmanFilter
from ._central_difference_transform import CDWeights, make_cdkf_weights


class CentralDifferenceTransformFilter[
    CovarianceT: (CovarianceMatrix, CovarianceFactor),
](LocalApproximationKalmanFilter[CovarianceT, CovarianceFactor]):
    def __init__(self, scale_factor: float) -> None:
        self._scale_factor = scale_factor

    def estimate(
        self,
        state: StateVector,
        state_covariance: CovarianceT,
        observation: ObservationVector,
        model: StateSpaceModel,
        transition_input: ControlVector,
        observation_input: ControlVector,
    ) -> KalmanFilterResult[CovarianceT, CovarianceFactor]:
        """Predict and update the state using central differences.

        :param state: Posterior state mean at k-1.
        :param state_covariance: State covariance at k-1, or its square-root factor for ``SRCDKF``.
        :param observation: Measurement at k.
        :param model: State-space model supplying the transition and observation
            functions and their noise distributions.
        :param transition_input: Control for the transition from k-1 to k, or ``None``.
        :param observation_input: Control for the measurement at k, or ``None``.
        :return: The updated state mean, updated state covariance (a factor for ``SRCDKF``),
            and a ``KalmanFilterState`` containing the predictions, innovation, and gain.
            The predicted state and observation covariances in ``KalmanFilterState``
            are stored as lower and upper triangular factors, respectively.
        """
        weights = make_cdkf_weights(self._scale_factor, model)

        # Generate sigma points for the state
        unscaled_state_offsets = self.eval_state_sigma_points_offsets(model, state_covariance)
        state_sigma_points = generate_symmetric_sigma_points(
            (np.vstack((state, model.state_noise.mean))), unscaled_state_offsets, self._scale_factor
        )

        # Propagate state sigma points through state model
        predicted_state = model.transition_func(
            state_sigma_points[: model.state_dim, :], state_sigma_points[model.state_dim :, :], transition_input
        )
        predicted_state_mean, a, b = self._compute_central_difference_terms(predicted_state, weights.state_weights)
        predicted_lower_state_covariance_factor = lower_qr_covariance_factor(a, b)

        # Generate sigma points for the observations
        unscaled_observation_offsets = self.eval_observation_sigma_points_offsets(model, predicted_lower_state_covariance_factor)
        observation_sigma_points = generate_symmetric_sigma_points(
            np.vstack((predicted_state_mean, model.observation_noise.mean)), unscaled_observation_offsets, self._scale_factor
        )

        # Propagate observation sigma points through observation model
        predicted_observation = model.observation_func(
            observation_sigma_points[: model.state_dim, :],
            observation_sigma_points[model.state_dim :, :],
            observation_input,
        )
        predicted_observation_mean, c, d = self._compute_central_difference_terms(predicted_observation, weights.observation_weights)
        lower_observation_covariance_factor = lower_qr_covariance_factor(c, d)

        # Correction (measurement update)
        c_state, c_noise = np.hsplit(c, [model.state_dim])
        cross_covariance = predicted_lower_state_covariance_factor @ c_state.T

        filter_gain = divide_inv(
            divide_inv(cross_covariance, lower_observation_covariance_factor.T),
            lower_observation_covariance_factor,
        )

        innovation = model.innovation(observation, predicted_observation_mean)
        updated_state = predicted_state_mean + filter_gain @ innovation
        lower_state_covariance_factor = lower_qr_covariance_factor(
            predicted_lower_state_covariance_factor - filter_gain @ c_state,
            filter_gain @ c_noise,
            filter_gain @ d,
        )
        updated_state_covariance = self.correct_state_covariance(lower_state_covariance_factor)

        filter_state = KalmanFilterState[CovarianceFactor](
            predicted_state_mean,
            predicted_lower_state_covariance_factor,
            predicted_observation_mean,
            lower_observation_covariance_factor.T,
            innovation,
            filter_gain,
        )

        return updated_state, updated_state_covariance, filter_state

    @abstractmethod
    def correct_state_covariance(
        self,
        lower_covariance_factor: CovarianceFactor,
    ) -> CovarianceT: ...

    @abstractmethod
    def eval_observation_sigma_points_offsets(
        self,
        model: StateSpaceModel,
        lower_covariance_factor: CovarianceFactor,
    ) -> Float64Matrix: ...

    @abstractmethod
    def eval_state_sigma_points_offsets(
        self,
        model: StateSpaceModel,
        state_covariance: CovarianceT,
    ) -> Float64Matrix: ...

    def _compute_central_difference_terms(
        self,
        points: Float64Matrix,
        weights: CDWeights,
    ) -> tuple[Float64Vector, Float64Matrix, Float64Matrix]:
        n_sigma_points = points.shape[1]

        if n_sigma_points < 3 or n_sigma_points % 2 == 0:
            raise ValueError("Expected one central point followed by symmetric point pairs")

        central = points[:, :1]
        others = points[:, 1:]
        positive, negative = np.hsplit(others, 2)

        mean = weights.central * central + weights.non_central * others.sum(axis=1, keepdims=True)
        first_order_points = weights.first_difference_scale * (positive - negative)
        second_order_points = weights.second_difference_scale * (positive + negative - 2 * central)

        return mean, first_order_points, second_order_points
