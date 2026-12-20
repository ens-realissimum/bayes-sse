from abc import abstractmethod

from bayes_sse._utils.matrix_utils import generate_third_degree_cubature_points
from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import (
    ControlVector,
    CovarianceFactor,
    CovarianceMatrix,
    CrossCovarianceMatrix,
    Float64Matrix,
    ObservationBatch,
    ObservationVector,
    StateBatch,
    StateVector,
)

from ._base import KalmanFilterResult, KalmanFilterState, LocalApproximationKalmanFilter
from ._cubature_transform import ThirdDegreeCubatureRule, make_third_degree_cubature_rule


class CubatureTransformFilter[
    CovarianceT: (CovarianceMatrix, CovarianceFactor),
](LocalApproximationKalmanFilter[CovarianceT, CovarianceT]):
    """
    Base class for the third-degree cubature Kalman filter (``CKF``) and its
    square-root variant (``SRCKF``).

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
        pass

    def estimate(
        self,
        state: StateVector,
        state_covariance: CovarianceT,
        observation: ObservationVector,
        model: StateSpaceModel,
        transition_input: ControlVector,
        observation_input: ControlVector,
    ) -> KalmanFilterResult[CovarianceT, CovarianceT]:
        """Predict and update the state using third-degree cubature points.

        :param state: Posterior state mean at k-1.
        :param state_covariance: State covariance at k-1, or its square-root factor for ``SRCKF``.
        :param observation: Measurement at k.
        :param model: State-space model supplying the transition and observation
            functions and their noise distributions.
        :param transition_input: Control for the transition from k-1 to k, or ``None``.
        :param observation_input: Control for the measurement at k, or ``None``.
        :return: The updated state mean, updated state covariance,
            and a ``KalmanFilterState`` containing the predictions, innovation, and gain.
            ``SRCKF`` returns covariance factors for the updated state and predictions.
        """
        rule = make_third_degree_cubature_rule(model.state_dim)

        state_cubature_points = generate_third_degree_cubature_points(
            state,
            self.eval_cubature_points_offsets(rule, state_covariance),
        )

        predicted_state = model.transition_func(state_cubature_points, model.state_noise.mean, transition_input)
        predicted_state_mean = rule.weight * predicted_state.sum(axis=1, keepdims=True)
        predicted_state_covariance = self.predict_state_covariance(rule, model, predicted_state_mean, predicted_state)

        observation_cubature_points = generate_third_degree_cubature_points(
            predicted_state_mean,
            self.eval_cubature_points_offsets(rule, predicted_state_covariance),
        )

        predicted_observations = model.observation_func(observation_cubature_points, model.observation_noise.mean, observation_input)
        predicted_observation_mean = rule.weight * predicted_observations.sum(axis=1, keepdims=True)

        state_deviations = rule.sqrt_weight * (observation_cubature_points - predicted_state_mean)
        observation_deviations = rule.sqrt_weight * (predicted_observations - predicted_observation_mean)

        predicted_oservation_covariance = self.predict_observation_covariance(model, observation_deviations)
        cross_covariance = CrossCovarianceMatrix(state_deviations @ observation_deviations.T)
        filter_gain = self.eval_filter_gain(cross_covariance, predicted_oservation_covariance)

        innovation = model.innovation(observation, predicted_observation_mean)

        updated_state = predicted_state_mean + filter_gain @ innovation
        updated_state_covariance = self.correct_state_covariance(
            filter_gain,
            predicted_state_covariance,
            predicted_oservation_covariance,
            model,
            state_deviations,
            observation_deviations,
        )

        filter_state = KalmanFilterState[CovarianceT](
            predicted_state_mean,
            predicted_state_covariance,
            predicted_observation_mean,
            predicted_oservation_covariance,
            innovation,
            filter_gain,
        )

        return updated_state, updated_state_covariance, filter_state

    @abstractmethod
    def predict_observation_covariance(
        self,
        model: StateSpaceModel,
        observation_deviations: ObservationBatch,
    ) -> CovarianceT: ...

    @abstractmethod
    def predict_state_covariance(
        self,
        rule: ThirdDegreeCubatureRule,
        model: StateSpaceModel,
        predicted_state_mean: StateVector,
        predicted_cubature_points: StateBatch,
    ) -> CovarianceT: ...

    @abstractmethod
    def correct_state_covariance(
        self,
        filter_gain: Float64Matrix,
        predicted_state_covariance: CovarianceT,
        predicted_observation_covariance: CovarianceT,
        model: StateSpaceModel,
        state_deviations: StateBatch,
        observation_deviations: ObservationBatch,
    ) -> CovarianceT: ...

    @abstractmethod
    def eval_filter_gain(
        self,
        cross_covariance: CrossCovarianceMatrix,
        predicted_observation_covariance: CovarianceT,
    ) -> Float64Matrix: ...

    @abstractmethod
    def eval_cubature_points_offsets(
        self,
        rule: ThirdDegreeCubatureRule,
        covariance: CovarianceT,
    ) -> Float64Matrix: ...
