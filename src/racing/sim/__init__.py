"""Race session of N cars on a track (pure numpy functions over an immutable state).

Dependency direction (design D1 of add-race-session)::

     physics      track
         \\         /
          racing.sim          state, advance, laps, track limits, recovery, restart, placement
         /         \\
     render        env        (later stages)

``racing.sim`` imports only ``racing.physics``, ``racing.track`` and numpy; neither
physics nor track know about it. Manual driving with rendering and the Gymnasium
environment both build on this module, so the lap time in the HUD and the lap time the
agent learns on are computed by the same code.
"""

from .session import Events, Session, advance, make_session, place, recover, restart

__all__ = ["Session", "Events", "make_session", "advance", "recover", "restart", "place"]
