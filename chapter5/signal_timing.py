# =========================================
# ADAPTIVE TRAFFIC SIGNAL TIMING
# =========================================

# Timing bounds
MIN_GREEN_TIME  = 10   # seconds  (minimum green, even with 0 vehicles)
MAX_GREEN_TIME  = 90   # seconds  (maximum green, for very heavy traffic)
MAX_VEHICLES    = 50   # vehicle count that maps to MAX_GREEN_TIME


def calculate_signal_timing(total_vehicles):
    """
    Calculate traffic density and recommended green signal time
    based on current vehicle count.

    Green time scales LINEARLY with vehicle count:
        green_time = MIN + (count / MAX_VEHICLES) * (MAX - MIN)
    clamped to [MIN_GREEN_TIME, MAX_GREEN_TIME].

    This means every extra vehicle adds more green time
    rather than jumping between three fixed buckets.
    """

    vehicles = max(0, total_vehicles)

    # -----------------------------------------
    # DENSITY LABEL  (for display only)
    # -----------------------------------------
    if vehicles <= 10:
        density = "LOW"
    elif vehicles <= 25:
        density = "MEDIUM"
    else:
        density = "HIGH"

    # -----------------------------------------
    # ADAPTIVE GREEN TIME  (continuous formula)
    # -----------------------------------------
    ratio      = min(vehicles / MAX_VEHICLES, 1.0)   # 0.0 … 1.0
    green_time = MIN_GREEN_TIME + ratio * (MAX_GREEN_TIME - MIN_GREEN_TIME)
    green_time = int(round(green_time))

    return density, green_time


# =========================================
# TEST THE SIGNAL TIMING FUNCTION
# =========================================

if __name__ == "__main__":

    print("=================================")
    print("TRAFFIC SIGNAL TIMING TEST")
    print("=================================")

    # Test values
    test_vehicle_counts = [
        5,
        10,
        15,
        25,
        30,
        50
    ]

    for vehicles in test_vehicle_counts:

        density, green_time = calculate_signal_timing(
            vehicles
        )

        print(
            f"Vehicles: {vehicles:2d} | "
            f"Density: {density:7s} | "
            f"Green Time: {green_time} seconds"
        )

    print("=================================")