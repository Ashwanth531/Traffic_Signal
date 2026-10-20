# =========================================
# FOUR-WAY TRAFFIC ANALYZER  (v5 - unique-total demand)
# =========================================
# Uses the cumulative unique-vehicle count
# (unique_total from VideoWorker) rather than
# the per-frame instantaneous count as the
# primary demand metric for adaptive timing.
#
# WHY:
#   Per-frame count fluctuates between 0 and
#   ~5 (only cars visible right now), making
#   all directions look identical → same green.
#
#   Unique-total grows monotonically and
#   reflects true traffic volume on each road.
#
# ADAPTIVE TIMING FORMULA (per direction):
#   ratio = direction_unique_total / sum_all_unique_totals
#   green = MIN + ratio * (MAX - MIN)  [clamped MIN..MAX]
#
# DENSITY LABELS use the per-frame smoothed
# count (for instant feedback displays).
# =========================================

from collections import deque


# -----------------------------------------
# DENSITY THRESHOLDS (for labels only)
# -----------------------------------------
LOW_THRESHOLD = 4    # 0-4  vehicles in frame -> LOW
MED_THRESHOLD = 9    # 5-9  vehicles in frame -> MEDIUM
                     # 10+  vehicles in frame -> HIGH

# -----------------------------------------
# ADAPTIVE SIGNAL TIMING BOUNDS
# -----------------------------------------
MIN_GREEN_TIME = 10    # seconds (reduced so differences are visible)
MAX_GREEN_TIME = 60    # seconds
YELLOW_TIME    = 4     # seconds
ALL_RED_TIME   = 2     # seconds

# -----------------------------------------
# SMOOTHING WINDOW for density labels
# -----------------------------------------
SMOOTHING_WINDOW = 4   # fewer samples → reacts faster to traffic changes


# -----------------------------------------
# PER-DIRECTION SMOOTHED COUNT STATE
# (used ONLY for density labels)
# -----------------------------------------

class DirectionSmoother:
    """
    Maintains a rolling window of recent vehicle counts for ONE
    direction and returns a smoothed (averaged) count.
    Used for density labels (LOW / MEDIUM / HIGH) only.
    """

    def __init__(self, window: int = SMOOTHING_WINDOW):
        self._history = deque(maxlen=window)

    def update(self, raw_count: int) -> float:
        self._history.append(max(0, raw_count))
        return sum(self._history) / len(self._history)

    def smoothed(self) -> float:
        if not self._history:
            return 0.0
        return sum(self._history) / len(self._history)

    def reset(self):
        self._history.clear()


# Module-level smoothers (persist across calls)
_smoothers = {
    "north": DirectionSmoother(),
    "south": DirectionSmoother(),
    "east":  DirectionSmoother(),
    "west":  DirectionSmoother(),
}


def reset_smoothers():
    """Reset all smoothers (call at start of a new session)."""
    for s in _smoothers.values():
        s.reset()


# -----------------------------------------
# DENSITY HELPERS
# -----------------------------------------

def get_density(smoothed_count: float) -> str:
    if smoothed_count <= LOW_THRESHOLD:
        return "LOW"
    elif smoothed_count <= MED_THRESHOLD:
        return "MEDIUM"
    else:
        return "HIGH"


def _density_to_green(density: str) -> int:
    """Map density label → a guaranteed-distinct green time."""
    return {
        "LOW":    MIN_GREEN_TIME,
        "MEDIUM": (MIN_GREEN_TIME + MAX_GREEN_TIME) // 2,  # 35s
        "HIGH":   MAX_GREEN_TIME,
    }.get(density, MIN_GREEN_TIME)


def get_green_time_for_direction(
    direction: str,
    unique_totals: dict,
) -> int:
    """
    Compute adaptive green time for ONE direction using CUMULATIVE
    unique vehicle totals (not per-frame instantaneous counts).

    Parameters
    ----------
    direction     : "north", "east", "south", or "west"
    unique_totals : {direction: int}  — cumulative unique count per direction

    Returns
    -------
    int — green time in seconds, clamped to [MIN_GREEN_TIME, MAX_GREEN_TIME]
    """
    total = sum(unique_totals.get(d, 0) for d in unique_totals)

    if total <= 0:
        # No detection data yet — return MIN so first phase is short and
        # subsequent phases benefit from accumulated detection data.
        return MIN_GREEN_TIME

    my_count = unique_totals.get(direction, 0)
    ratio    = my_count / total          # 0.0 … 1.0
    green    = MIN_GREEN_TIME + ratio * (MAX_GREEN_TIME - MIN_GREEN_TIME)
    green    = max(MIN_GREEN_TIME, min(MAX_GREEN_TIME, green))
    return int(round(green))


# Legacy helpers kept for backward compatibility
def get_green_time_from_load(ns_load, ew_load, for_pair):
    total_load = ns_load + ew_load
    if total_load <= 0:
        return MIN_GREEN_TIME
    my_load = ns_load if for_pair == "NS" else ew_load
    ratio = my_load / total_load
    green = MIN_GREEN_TIME + ratio * (MAX_GREEN_TIME - MIN_GREEN_TIME)
    return int(round(max(MIN_GREEN_TIME, min(MAX_GREEN_TIME, green))))


def get_green_time(density: str) -> int:
    return _density_to_green(density)


# -----------------------------------------
# MAIN ANALYSIS FUNCTION
# -----------------------------------------

def analyze_intersection(
    counts_per_direction: dict,
    unique_totals: dict = None,
) -> dict:
    """
    Given vehicle counts for all four directions, return per-direction
    density + adaptive green times.

    Parameters
    ----------
    counts_per_direction : dict
        Keys: "north", "south", "east", "west"
        Values: dicts with at minimum key "total" (int)
        (per-frame instantaneous counts from YOLO)

    unique_totals : dict, optional
        Keys: "north", "south", "east", "west"
        Values: int — cumulative unique vehicle counts from VideoWorker.unique_total
        When provided, green times are calculated from these (much more reliable).
        When None or all-zero, falls back to density-label-based timing.

    Returns
    -------
    dict with keys:
        "north", "south", "east", "west"  ->
            {
                "density":         "LOW"/"MEDIUM"/"HIGH",
                "smoothed_count":  float,
                "green_time":      int,
                "unique_total":    int,
            }
        "north_green_time"  -> int
        "east_green_time"   -> int
        "south_green_time"  -> int
        "west_green_time"   -> int
        "unique_totals"     -> dict  (passed-through for controller)
        # Legacy keys
        "ns_load"           -> float
        "ew_load"           -> float
        "ns_green_time"     -> int
        "ew_green_time"     -> int
    """
    if unique_totals is None:
        unique_totals = {d: 0 for d in ("north", "south", "east", "west")}

    result = {}
    smoothed_counts = {}

    for direction in ("north", "south", "east", "west"):
        raw_total = counts_per_direction.get(direction, {}).get("total", 0)
        smoother  = _smoothers.get(direction)
        if smoother is None:
            smoother = DirectionSmoother()
            _smoothers[direction] = smoother

        smoothed = smoother.update(raw_total)
        density  = get_density(smoothed)
        smoothed_counts[direction] = round(smoothed, 1)

        result[direction] = {
            "density":        density,
            "smoothed_count": round(smoothed, 1),
            "green_time":     MIN_GREEN_TIME,   # filled below
            "unique_total":   unique_totals.get(direction, 0),
        }

    # -------------------------------------------------------
    # ADAPTIVE GREEN TIME — uses unique_totals if available,
    # falls back to density label if all unique_totals == 0.
    # -------------------------------------------------------
    total_unique = sum(unique_totals.values())

    for direction in ("north", "south", "east", "west"):
        if total_unique > 0:
            # Primary path: ratio of cumulative unique vehicles
            gt = get_green_time_for_direction(direction, unique_totals)
        else:
            # Fallback path: density labels give clearly distinct times
            gt = _density_to_green(result[direction]["density"])
        result[direction]["green_time"] = gt

    # Convenience top-level keys
    result["north_green_time"] = result["north"]["green_time"]
    result["east_green_time"]  = result["east"]["green_time"]
    result["south_green_time"] = result["south"]["green_time"]
    result["west_green_time"]  = result["west"]["green_time"]
    result["unique_totals"]    = dict(unique_totals)

    # Legacy pair-load keys (informational only, not used for timing)
    ns_load = round(smoothed_counts["north"] + smoothed_counts["south"], 1)
    ew_load = round(smoothed_counts["east"]  + smoothed_counts["west"],  1)
    result["ns_load"]       = ns_load
    result["ew_load"]       = ew_load
    result["ns_green_time"] = result["north"]["green_time"]
    result["ew_green_time"] = result["east"]["green_time"]

    return result
