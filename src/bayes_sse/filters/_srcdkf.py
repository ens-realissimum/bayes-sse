from typing import cast

from scipy.linalg import block_diag

from bayes_sse.inference.gssm import StateSpaceModel
from bayes_sse.typing import CovarianceFactor, Float64Matrix

from ._cdkf_base import CentralDifferenceTransformFilter


class SRCDKF(CentralDifferenceTransformFilter[CovarianceFactor]):
    """
    Square-root central difference Kalman filter.

    ``estimate`` uses state and noise covariance factors to generate the
    sigma points and returns the updated state covariance as a factor.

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
        return f"SR CDKF. Scale factor: {self._scale_factor}"

    def correct_state_covariance(
        self,
        lower_covariance_factor: CovarianceFactor,
    ) -> CovarianceFactor:
        return lower_covariance_factor

    def eval_observation_sigma_points_offsets(
        self,
        model: StateSpaceModel,
        lower_covariance_factor: CovarianceFactor,
    ) -> Float64Matrix:
        return cast(
            Float64Matrix,
            block_diag(lower_covariance_factor, model.observation_noise.covariance),
        )

    def eval_state_sigma_points_offsets(
        self,
        model: StateSpaceModel,
        state_covariance: CovarianceFactor,
    ) -> Float64Matrix:
        return cast(Float64Matrix, block_diag(state_covariance, model.state_noise.covariance))
