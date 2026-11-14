"""Track configuration: one immutable dataclass, no magic numbers elsewhere (design D11)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackConfig:
    """Numerical settings of track construction, validation and localization (SI units).

    Track width and explicit minisector boundaries belong to the layout, not here.
    """

    ds_max: float = 0.5                # m, maximum step of the dense tables
    kappa_w_max: float = 0.9           # limit of kappa * w_inner, in (0, 1)
    closure_tol: float = 1e-6          # m, allowed gap between end and start of the centerline
    turn_tol: float = 1e-9             # rad, allowed deviation of the total turn from +-2*pi
    min_closing_length: float = 10.0   # m, minimum length of a fitted closing straight
    overlap_sep_factor: float = 4.0    # s-separation threshold of the overlap check, in units of w_max
    window_back: float = 5.0           # m, local search window behind the hint
    window_fwd: float = 15.0           # m, local search window ahead of the hint
    fallback_margin: float = 10.0      # m, allowed distance beyond the edge before falling back to global search
    quad_max_step: float = 1.0         # m, Gauss-Legendre sub-interval for clothoids
    minisector_length: float = 100.0   # m, target minisector length of the default equal division
    n_sectors: int = 3                 # number of sectors (groups of whole minisectors)

    def __post_init__(self) -> None:
        if isinstance(self.n_sectors, bool) or not isinstance(self.n_sectors, int) or self.n_sectors < 1:
            raise ValueError(f"n_sectors must be an integer >= 1, got {self.n_sectors!r}")
        positive = (
            "ds_max", "min_closing_length", "overlap_sep_factor", "window_fwd", "quad_max_step",
            "minisector_length",
        )
        for name in positive:
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        non_negative = ("closure_tol", "turn_tol", "window_back", "fallback_margin")
        for name in non_negative:
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        if not 0.0 < self.kappa_w_max < 1.0:
            raise ValueError(f"kappa_w_max must be in (0, 1), got {self.kappa_w_max!r}")
