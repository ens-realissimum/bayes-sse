from dataclasses import dataclass

import numpy as np

from bayes_sse.typing import (
    CovarianceMatrix,
    CrossCovarianceMatrix,
    Float64Matrix,
    Float64Vector,
    IntegrationPoints,
    IntegrationWeights,
    ObservationBatch,
    StateBatch,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class IntegrationRule:
    """Integration points and weights for High-Degree non-linear Kalman Filters."""

    normalized_points: IntegrationPoints
    weights: IntegrationWeights

    def mean(self, values: Float64Matrix) -> Float64Vector:
        return values @ self.weights

    def offsets(self, covariance: CovarianceMatrix) -> Float64Matrix:
        return np.linalg.cholesky(covariance) @ self.normalized_points

    def covariance(self, deviations: Float64Matrix) -> CovarianceMatrix:
        # P = D*diag(w)*D.T => broadcasting instead of diag(wj
        return CovarianceMatrix((deviations * self.weights.T) @ deviations.T)

    def cross_covariance(
        self,
        state_deviations: StateBatch,
        observation_deviations: ObservationBatch,
    ) -> CrossCovarianceMatrix:
        return CrossCovarianceMatrix(
            (state_deviations * self.weights.T) @ observation_deviations.T,
        )
