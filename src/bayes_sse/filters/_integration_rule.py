from dataclasses import dataclass

from bayes_sse.typing import IntegrationPoints, IntegrationWeights


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class IntegrationRule:
    """Integration points and weights."""

    points: IntegrationPoints
    weights: IntegrationWeights
