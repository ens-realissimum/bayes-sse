from abc import abstractmethod

import numpy as np

from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import (
    ControlVector,
    CovarianceMatrix,
    ObservationVector,
    StateVector,
)

from ._base import KalmanFilterResult, KalmanFilterState, LocalApproximationKalmanFilter
from ._integration_rule import IntegrationRule


class NumericalIntegrationKalmanFilter(
    LocalApproximationKalmanFilter[CovarianceMatrix, CovarianceMatrix],
):
    """
    Base class for high-degree local approximation Kalman filters.

    Subclasses implement ``eval_integration_rule(model)`` to return the
    integration points and weights for a model. ``estimate`` uses that rule
    in the prediction and measurement updates. Examples include fifth-degree
    cubature and Gauss-Hermite quadrature filters.

    The state-space equations for a single step are::

        x(k) = f(x(k-1), v(k-1), u1(k-1))
        z(k) = h(x(k), n(k), u2(k))

    Here ``f`` and ``h`` are the model's ``transition_func`` and ``observation_func``.
    The noises are ``v`` and ``n``. The controls ``u1`` and ``u2`` are
    ``transition_input`` and ``observation_input``, respectively.
    """

    def estimate(
        self,
        state: StateVector,
        state_covariance: CovarianceMatrix,
        observation: ObservationVector,
        model: StateSpaceModel,
        transition_input: ControlVector,
        observation_input: ControlVector,
    ) -> KalmanFilterResult[CovarianceMatrix, CovarianceMatrix]:
        """Predict and update the state using the points and weights from ``eval_integration_rule``.

        :param state: Posterior state mean at k-1.
        :param state_covariance: Posterior state covariance at k-1.
        :param observation: Measurement at k.
        :param model: State-space model supplying the transition and observation
            functions and their noise distributions.
        :param transition_input: Control for the transition from k-1 to k.
        :param observation_input: Control for the measurement at k.
        :return: The updated state mean, updated state covariance,
            and a ``KalmanFilterState`` containing the predictions, innovation, and gain.
        """
        rule = self.eval_integration_rule(model.state_dim)

        state_sigma_points = state + rule.offsets(state_covariance)
        propagated_state = model.transition_func(
            state_sigma_points,
            model.state_noise.mean,
            transition_input,
        )

        predicted_state_mean = rule.mean(propagated_state)
        predicted_state_covariance = CovarianceMatrix(
            rule.covariance(propagated_state - predicted_state_mean) + model.state_noise.covariance,
        )

        predicted_state_offsets = rule.offsets(predicted_state_covariance)
        predicted_state_sigma_points = predicted_state_mean + predicted_state_offsets

        predicted_observations = model.observation_func(
            predicted_state_sigma_points,
            model.observation_noise.mean,
            observation_input,
        )
        predicted_observation_mean = rule.mean(predicted_observations)

        observation_deviations = predicted_observations - predicted_observation_mean
        predicted_observation_covariance = CovarianceMatrix(
            rule.covariance(observation_deviations) + model.observation_noise.covariance,
        )

        cross_covariance = rule.cross_covariance(predicted_state_offsets, observation_deviations)

        filter_gain = cross_covariance @ np.linalg.pinv(predicted_observation_covariance)
        innovation = model.innovation(observation, predicted_observation_mean)

        updated_state = predicted_state_mean + filter_gain @ innovation
        updated_state_covariance = CovarianceMatrix(
            predicted_state_covariance - filter_gain @ predicted_observation_covariance @ filter_gain.T
        )

        filter_state = KalmanFilterState[CovarianceMatrix](
            predicted_state_mean,
            predicted_state_covariance,
            predicted_observation_mean,
            predicted_observation_covariance,
            innovation,
            filter_gain,
        )

        return updated_state, updated_state_covariance, filter_state

    @abstractmethod
    def eval_integration_rule(
        self,
        state_dim: int,
    ) -> IntegrationRule: ...
