# =========================================
# FOUR-WAY SIGNAL CONTROLLER  (v4 - individual directions)
# =========================================
# Twelve-phase signal state machine.
#
# Phase sequence (repeating):
#   1.  NORTH GREEN   | East, South, West RED
#   2.  NORTH YELLOW  | East, South, West RED
#   3.  ALL RED       (safety interval after North)
#   4.  EAST GREEN    | North, South, West RED
#   5.  EAST YELLOW   | North, South, West RED
#   6.  ALL RED       (safety interval after East)
#   7.  SOUTH GREEN   | North, East, West RED
#   8.  SOUTH YELLOW  | North, East, West RED
#   9.  ALL RED       (safety interval after South)
#   10. WEST GREEN    | North, East, South RED
#   11. WEST YELLOW   | North, East, South RED
#   12. ALL RED       (safety interval after West)
#   → repeat
#
# KEY INVARIANTS:
# 1. EXACTLY ONE direction is GREEN at any moment.
#    All other three are RED (or YELLOW for the active direction only).
#
# 2. Green duration is calculated ONCE when a green phase starts,
#    then LOCKED for the entire phase. The countdown never jumps.
#
# 3. Adaptive timing is based on each direction's own smoothed load
#    relative to the total intersection load (4-direction sum).
#
# 4. Safety validator at every update() call enforces ≤1 GREEN.
# =========================================

import time
from .traffic_analyzer import (
    YELLOW_TIME,
    ALL_RED_TIME,
    MIN_GREEN_TIME,
    MAX_GREEN_TIME,
)


# -----------------------------------------
# SIGNAL STATES
# -----------------------------------------
RED    = "RED"
YELLOW = "YELLOW"
GREEN  = "GREEN"

DIRECTIONS = ["north", "east", "south", "west"]


# -----------------------------------------
# PHASE CONSTANTS
# -----------------------------------------
PHASE_NORTH_GREEN  = 1
PHASE_NORTH_YELLOW = 2
PHASE_ALL_RED_N    = 3
PHASE_EAST_GREEN   = 4
PHASE_EAST_YELLOW  = 5
PHASE_ALL_RED_E    = 6
PHASE_SOUTH_GREEN  = 7
PHASE_SOUTH_YELLOW = 8
PHASE_ALL_RED_S    = 9
PHASE_WEST_GREEN   = 10
PHASE_WEST_YELLOW  = 11
PHASE_ALL_RED_W    = 12


# Which direction is active (GREEN/YELLOW) for each phase
_ACTIVE_DIRECTION = {
    PHASE_NORTH_GREEN:  "north",
    PHASE_NORTH_YELLOW: "north",
    PHASE_ALL_RED_N:    None,
    PHASE_EAST_GREEN:   "east",
    PHASE_EAST_YELLOW:  "east",
    PHASE_ALL_RED_E:    None,
    PHASE_SOUTH_GREEN:  "south",
    PHASE_SOUTH_YELLOW: "south",
    PHASE_ALL_RED_S:    None,
    PHASE_WEST_GREEN:   "west",
    PHASE_WEST_YELLOW:  "west",
    PHASE_ALL_RED_W:    None,
}


PHASE_LABELS = {
    PHASE_NORTH_GREEN:  "NORTH GREEN",
    PHASE_NORTH_YELLOW: "NORTH YELLOW",
    PHASE_ALL_RED_N:    "ALL RED (Safety)",
    PHASE_EAST_GREEN:   "EAST GREEN",
    PHASE_EAST_YELLOW:  "EAST YELLOW",
    PHASE_ALL_RED_E:    "ALL RED (Safety)",
    PHASE_SOUTH_GREEN:  "SOUTH GREEN",
    PHASE_SOUTH_YELLOW: "SOUTH YELLOW",
    PHASE_ALL_RED_S:    "ALL RED (Safety)",
    PHASE_WEST_GREEN:   "WEST GREEN",
    PHASE_WEST_YELLOW:  "WEST YELLOW",
    PHASE_ALL_RED_W:    "ALL RED (Safety)",
}

NEXT_PHASE_LABELS = {
    PHASE_NORTH_GREEN:  "NORTH YELLOW",
    PHASE_NORTH_YELLOW: "ALL RED (Safety)",
    PHASE_ALL_RED_N:    "EAST GREEN",
    PHASE_EAST_GREEN:   "EAST YELLOW",
    PHASE_EAST_YELLOW:  "ALL RED (Safety)",
    PHASE_ALL_RED_E:    "SOUTH GREEN",
    PHASE_SOUTH_GREEN:  "SOUTH YELLOW",
    PHASE_SOUTH_YELLOW: "ALL RED (Safety)",
    PHASE_ALL_RED_S:    "WEST GREEN",
    PHASE_WEST_GREEN:   "WEST YELLOW",
    PHASE_WEST_YELLOW:  "ALL RED (Safety)",
    PHASE_ALL_RED_W:    "NORTH GREEN",
}

PHASE_SEQUENCE = [
    PHASE_NORTH_GREEN,
    PHASE_NORTH_YELLOW,
    PHASE_ALL_RED_N,
    PHASE_EAST_GREEN,
    PHASE_EAST_YELLOW,
    PHASE_ALL_RED_E,
    PHASE_SOUTH_GREEN,
    PHASE_SOUTH_YELLOW,
    PHASE_ALL_RED_S,
    PHASE_WEST_GREEN,
    PHASE_WEST_YELLOW,
    PHASE_ALL_RED_W,
]

# Green phases (used to identify when to lock adaptive green time)
_GREEN_PHASES  = {PHASE_NORTH_GREEN, PHASE_EAST_GREEN,
                  PHASE_SOUTH_GREEN, PHASE_WEST_GREEN}
_YELLOW_PHASES = {PHASE_NORTH_YELLOW, PHASE_EAST_YELLOW,
                  PHASE_SOUTH_YELLOW, PHASE_WEST_YELLOW}
_ALLRED_PHASES = {PHASE_ALL_RED_N, PHASE_ALL_RED_E,
                  PHASE_ALL_RED_S, PHASE_ALL_RED_W}

# Map green phase → direction
_GREEN_PHASE_DIRECTION = {
    PHASE_NORTH_GREEN: "north",
    PHASE_EAST_GREEN:  "east",
    PHASE_SOUTH_GREEN: "south",
    PHASE_WEST_GREEN:  "west",
}


# -----------------------------------------
# PHASE SIGNAL BUILDER
# -----------------------------------------

def _phase_signals(phase: int) -> dict:
    """
    Return {north, east, south, west} → signal state.

    INVARIANT: exactly 0 or 1 direction is non-RED.
    All-RED phases and unknown phases → all RED.
    """
    active = _ACTIVE_DIRECTION.get(phase)

    if active is None:
        # ALL RED phase
        return {d: RED for d in DIRECTIONS}

    if phase in _GREEN_PHASES:
        state = GREEN
    elif phase in _YELLOW_PHASES:
        state = YELLOW
    else:
        # Defensive fallback
        return {d: RED for d in DIRECTIONS}

    signals = {d: RED for d in DIRECTIONS}
    signals[active] = state
    return signals


# -----------------------------------------
# SAFETY VALIDATOR
# -----------------------------------------

def _validate_signals(signals: dict) -> dict:
    """
    Enforce: at most 1 direction GREEN.
    If more than one GREEN is detected (should never happen with the
    new state machine, but kept as a hard safety net), clear all to RED.
    """
    green_dirs = [d for d in DIRECTIONS if signals.get(d) == GREEN]
    if len(green_dirs) > 1:
        # INVALID STATE — force all RED
        return {d: RED for d in DIRECTIONS}
    return signals


# -----------------------------------------
# ADAPTIVE GREEN TIME (per-direction)
# -----------------------------------------

def _compute_direction_green(direction: str, analysis: dict) -> int:
    """
    Calculate and lock adaptive green time for ONE direction.

    PRIMARY metric: cumulative unique_totals from analysis["unique_totals"].
    These grow monotonically and robustly reflect true road demand.

    FALLBACK: per-direction green_time already computed by traffic_analyzer
    (uses density labels when unique_totals are all zero).

    Returns int seconds, clamped to [MIN_GREEN_TIME, MAX_GREEN_TIME].
    """
    # Primary path — use cumulative unique vehicle counts
    unique_totals = analysis.get("unique_totals", {})
    total_unique  = sum(unique_totals.values())

    if total_unique > 0:
        my_count = unique_totals.get(direction, 0)
        ratio    = my_count / total_unique   # 0.0 … 1.0
        green    = MIN_GREEN_TIME + ratio * (MAX_GREEN_TIME - MIN_GREEN_TIME)
        green    = max(MIN_GREEN_TIME, min(MAX_GREEN_TIME, green))
        return int(round(green))

    # Fallback path — use pre-computed green_time from traffic_analyzer
    # (already based on density labels when unique_totals == 0)
    precomputed = analysis.get(direction, {}).get("green_time", MIN_GREEN_TIME)
    return int(precomputed)


class FourWaySignalController:
    """
    Manages the 12-phase individual-direction signal cycle.

    KEY BEHAVIOUR
    -------------
    * Exactly ONE direction is GREEN at any time.
      All other three directions are RED.

    * Green duration is calculated ONCE at the moment a green phase
      starts (using traffic data at that moment) and then LOCKED for
      the entire phase.  The countdown never jumps mid-phase.

    * Adaptive timing example (total load = 26):
        North = 12 → ratio 0.462 → green 36s
        East  =  3 → ratio 0.115 → green 20s
        South =  9 → ratio 0.346 → green 31s
        West  =  2 → ratio 0.077 → green 18s  (all clamped 15-60s)

    * Safety validator runs on every update() call.

    Call update() on every processing iteration (~2-5 fps is fine).
    """

    def __init__(self):
        self._phase_idx        = 0
        self._phase_start      = time.time()
        self._current_duration = float(MIN_GREEN_TIME)

        # Locked per-direction green durations (updated at each green transition)
        self._green_times: dict = {d: MIN_GREEN_TIME for d in DIRECTIONS}

        # Cache of latest analysis for reference
        self._last_analysis: dict = {}

        # Flag: have we computed timing for the INITIAL (North) green phase?
        # On the very first update() call that has real detection data,
        # we recalculate North's green time so it's not stuck at MIN.
        self._initial_phase_timed = False

    # ------------------------------------------------------------------
    def _current_phase(self) -> int:
        return PHASE_SEQUENCE[self._phase_idx]

    def _fixed_duration_for_phase(self, phase: int) -> float:
        """Return the LOCKED duration for a phase."""
        if phase in _GREEN_PHASES:
            direction = _GREEN_PHASE_DIRECTION[phase]
            return float(self._green_times[direction])
        elif phase in _YELLOW_PHASES:
            return float(YELLOW_TIME)
        else:
            # ALL RED
            return float(ALL_RED_TIME)

    def _advance_phase(self, analysis: dict):
        """
        Move to the next phase and lock its duration immediately.

        Green duration for a direction is calculated HERE — at phase
        transition time — using the freshest traffic data available.
        It will NOT change again until the NEXT time that direction
        enters its green phase.
        """
        self._phase_idx   = (self._phase_idx + 1) % len(PHASE_SEQUENCE)
        self._phase_start = time.time()
        next_phase        = PHASE_SEQUENCE[self._phase_idx]

        # Only (re)calculate green time when entering a green phase.
        if next_phase in _GREEN_PHASES:
            direction = _GREEN_PHASE_DIRECTION[next_phase]
            self._green_times[direction] = _compute_direction_green(
                direction, analysis
            )

        self._current_duration = self._fixed_duration_for_phase(next_phase)

    # ------------------------------------------------------------------
    def update(self, analysis: dict) -> dict:
        """
        Advance the state machine if the current phase has expired.

        Parameters
        ----------
        analysis : dict
            Output from traffic_analyzer.analyze_intersection().
            Must contain per-direction dicts with "smoothed_count".

        Returns
        -------
        dict with keys:
            phase              : int
            phase_label        : str
            signals            : {north, east, south, west} → state
            remaining          : float  (seconds left in this phase)
            duration           : float  (locked duration of this phase)
            next_label         : str
            active_direction   : str or None
            north_green_time   : int
            east_green_time    : int
            south_green_time   : int
            west_green_time    : int
            analysis           : dict   (full analysis for panels)

            # Legacy keys kept for backward-compatible visualisation panels
            ns_load            : float  (north + south smoothed sum)
            ew_load            : float  (east  + west  smoothed sum)
            ns_green_time      : int    (north green time — legacy alias)
            ew_green_time      : int    (east  green time — legacy alias)
        """
        if analysis:
            self._last_analysis = analysis

        # ------- Fix initial phase: recompute North green once data arrives ----
        # North GREEN starts immediately on __init__ without a transition, so
        # _compute_direction_green is never called for it in the first cycle.
        # As soon as unique_total data is non-zero we lock in a real green time.
        if (not self._initial_phase_timed
                and self._current_phase() == PHASE_NORTH_GREEN):
            unique_totals = analysis.get("unique_totals", {})
            if sum(unique_totals.values()) > 0:
                new_duration = float(_compute_direction_green("north", analysis))
                # Only extend/shorten if we still have enough remaining time
                elapsed_now  = time.time() - self._phase_start
                if elapsed_now < new_duration:          # don't shorten past now
                    self._green_times["north"] = int(new_duration)
                    self._current_duration     = new_duration
                self._initial_phase_timed = True

        # ------- Check if current phase has expired -------------------
        phase     = self._current_phase()
        elapsed   = time.time() - self._phase_start
        remaining = max(0.0, self._current_duration - elapsed)

        if remaining <= 0:
            self._advance_phase(analysis)
            phase     = self._current_phase()
            remaining = self._current_duration

        signals = _phase_signals(phase)
        signals = _validate_signals(signals)   # safety net

        # ---- derived convenience values -----
        active_dir = _ACTIVE_DIRECTION.get(phase)

        # Legacy pair-load values (kept so old visualization code
        # doesn't crash; they are NO LONGER used for timing).
        n_sc = analysis.get("north", {}).get("smoothed_count", 0.0)
        s_sc = analysis.get("south", {}).get("smoothed_count", 0.0)
        e_sc = analysis.get("east",  {}).get("smoothed_count", 0.0)
        w_sc = analysis.get("west",  {}).get("smoothed_count", 0.0)
        ns_load = round(n_sc + s_sc, 1)
        ew_load = round(e_sc + w_sc, 1)

        return {
            "phase":            phase,
            "phase_label":      PHASE_LABELS.get(phase, "UNKNOWN"),
            "signals":          signals,
            "remaining":        remaining,
            "duration":         self._current_duration,
            "next_label":       NEXT_PHASE_LABELS.get(phase, ""),
            "active_direction": active_dir,
            # Per-direction locked green times
            "north_green_time": self._green_times["north"],
            "east_green_time":  self._green_times["east"],
            "south_green_time": self._green_times["south"],
            "west_green_time":  self._green_times["west"],
            # Full analysis for rendering panels
            "analysis":         self._last_analysis,
            # Legacy keys (backward compat)
            "ns_load":          ns_load,
            "ew_load":          ew_load,
            "ns_green_time":    self._green_times["north"],
            "ew_green_time":    self._green_times["east"],
        }
