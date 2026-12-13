from dataclasses import dataclass
from functools import lru_cache
from math import sqrt


@dataclass(frozen=True, slots=True, kw_only=True)
class ThirdDegreeCubatureRule:
    n_points: int
    radius: float
    weight: float
    sqrt_weight: float


@lru_cache
def make_third_degree_cubature_rule(state_dimension: int) -> ThirdDegreeCubatureRule:
    if state_dimension <= 0:
        raise ValueError("Dimension must be positive.")

    n_points = 2 * state_dimension
    weight = 1 / n_points

    return ThirdDegreeCubatureRule(
        n_points=n_points,
        radius=sqrt(state_dimension),
        weight=weight,
        sqrt_weight=sqrt(weight),
    )
