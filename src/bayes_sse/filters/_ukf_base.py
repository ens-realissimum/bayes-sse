from abc import abstractmethod

import numpy as np

from bayes_sse._utils.matrix_utils import generate_symmetric_sigma_points
from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import (
    ControlVector,
    CovarianceFactor,
    CovarianceMatrix,
    CrossCovarianceMatrix,
    Float64Matrix,
    Float64Vector,
    ObservationBatch,
    ObservationVector,
    StateBatch,
    StateVector,
)

from ._base import KalmanFilterResult, KalmanFilterState, LocalApproximationKalmanFilter
from ._unscented_transform import UTWeights, make_ut_weights


class UnscentedTransformFilter[
    CovarianceT: (CovarianceMatrix, CovarianceFactor),
](LocalApproximationKalmanFilter[CovarianceT, CovarianceT]):
    def __init__(self, alpha: float, beta: float, kappa: float):
        self._alpha = alpha
        self._beta = beta
        self._kappa = kappa

    def estimate(
        self,
        state: StateVector,
        state_covariance: CovarianceT,
        observation: ObservationVector,
        model: StateSpaceModel,
        transition_input: ControlVector,
        observation_input: ControlVector,
    ) -> KalmanFilterResult[CovarianceT, CovarianceT]:
        """Predict and update the state with the unscented transform.

        :param state: Posterior state mean at k-1.
        :param state_covariance: State covariance at k-1, or its square-root factor for ``SRUKF``.
        :param observation: Measurement at k.
        :param model: State-space model supplying the transition and observation
            functions and their noise distributions.
        :param transition_input: Control for the transition from k-1 to k, or ``None``.
        :param observation_input: Control for the measurement at k, or ``None``.
        :return: The updated state mean, updated state covariance,
            and a ``KalmanFilterState`` containing the predictions, innovation, and gain.
            ``SRUKF`` returns covariance factors for the updated state and predictions.
        """
        _lambda = self._alpha**2 * (model.augmented_dim + self._kappa)
        weights = make_ut_weights(model.augmented_dim, self._alpha, self._beta, self._kappa)

        # Generate sigma points
        sigma_point_offsets = self.eval_sigma_points_offset(state_covariance, model)

        augmented_mean = np.concatenate((state, model.state_noise.mean, model.observation_noise.mean))
        sigma_points = generate_symmetric_sigma_points(augmented_mean, sigma_point_offsets, np.sqrt(_lambda))

        # Propagate sigma points through state model
        predicted_state = model.transition_func(
            sigma_points[: model.state_dim, :],
            sigma_points[model.state_dim : model.state_dim + model.state_noise_dim, :],
            transition_input,
        )
        predicted_state_mean = _weighted_mean(predicted_state, weights)
        state_deviations = predicted_state - predicted_state_mean
        predicted_state_covariance = self.predict_state_covariance(weights, state_deviations)

        # Propagate sigma points through observation model
        predicted_observation = model.observation_func(
            predicted_state,
            sigma_points[model.state_dim + model.state_noise_dim :, :],
            observation_input,
        )
        predicted_observation_mean = _weighted_mean(predicted_observation, weights)
        observation_deviations = predicted_observation - predicted_observation_mean
        predicted_observation_covariance = self.predict_observation_covariance(model, weights, observation_deviations)

        # Correction (measurement update)
        central_cross = state_deviations[:, :1] @ observation_deviations[:, :1].T
        noncentral_cross = state_deviations[:, 1:] @ observation_deviations[:, 1:].T
        cross_covariance = CrossCovarianceMatrix(weights.central_covariance * central_cross + weights.non_central * noncentral_cross)
        filter_gain = self.eval_filter_gain(cross_covariance, predicted_observation_covariance)
        innovation = model.innovation(observation, predicted_observation_mean)

        updated_state = predicted_state_mean + filter_gain @ innovation
        updated_state_covariance = self.correct_state_covariance(
            filter_gain,
            predicted_state_covariance,
            predicted_observation_covariance,
            model,
        )

        filter_state = KalmanFilterState(
            predicted_state_mean,
            predicted_state_covariance,
            predicted_observation_mean,
            predicted_observation_covariance,
            innovation,
            filter_gain,
        )

        return updated_state, updated_state_covariance, filter_state

    @abstractmethod
    def predict_observation_covariance(
        self,
        model: StateSpaceModel,
        weights: UTWeights,
        observation_deviations: ObservationBatch,
    ) -> CovarianceT: ...

    @abstractmethod
    def predict_state_covariance(
        self,
        weights: UTWeights,
        state_deviations: StateBatch,
    ) -> CovarianceT: ...

    @abstractmethod
    def correct_state_covariance(
        self,
        filter_gain: Float64Matrix,
        predicted_state_covariance: CovarianceT,
        predicted_observation_covariance: CovarianceT,
        model: StateSpaceModel,
    ) -> CovarianceT: ...

    @abstractmethod
    def eval_filter_gain(
        self,
        cross_covariance: CrossCovarianceMatrix,
        predicted_observation_covariance: CovarianceT,
    ) -> Float64Matrix: ...

    @abstractmethod
    def eval_sigma_points_offset(
        self,
        state_covariance: CovarianceT,
        model: StateSpaceModel,
    ) -> Float64Matrix: ...


def _weighted_mean(points: Float64Matrix, weights: UTWeights) -> Float64Vector:
    central = points[:, :1]
    noncentral_sum = points[:, 1:].sum(axis=1, keepdims=True)
    return weights.central_mean * central + weights.non_central * noncentral_sum
