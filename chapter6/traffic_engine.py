import cv2


# =========================================
# VEHICLE CLASS IDs
# =========================================

# 1 = bicycle
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

VEHICLE_CLASSES = [1, 2, 3, 5, 7]


# =========================================
# CONFIDENCE THRESHOLD
# =========================================

CONFIDENCE_THRESHOLD = 0.10


# =========================================
# PROCESS ONE FRAME
# =========================================

def process_frame(model, frame):

    # =====================================
    # YOLO DETECTION
    # =====================================

    results = model(
        frame,
        conf=CONFIDENCE_THRESHOLD,
        classes=VEHICLE_CLASSES,
        verbose=False
    )

    result = results[0]


    # =====================================
    # RESET COUNTERS
    # =====================================

    bicycle_count = 0
    car_count = 0
    motorcycle_count = 0
    bus_count = 0
    truck_count = 0


    # =====================================
    # PROCESS DETECTIONS
    # =====================================

    if result.boxes is not None:

        for box in result.boxes:

            # Class ID
            class_id = int(box.cls[0])

            # Confidence
            confidence = float(box.conf[0])


            # Check vehicle class

            if class_id not in VEHICLE_CLASSES:
                continue


            # =================================
            # COUNT VEHICLE
            # =================================

            if class_id == 1:

                bicycle_count += 1

            elif class_id == 2:

                car_count += 1

            elif class_id == 3:

                motorcycle_count += 1

            elif class_id == 5:

                bus_count += 1

            elif class_id == 7:

                truck_count += 1


            # =================================
            # GET BOUNDING BOX
            # =================================

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )


            # Vehicle name

            class_name = result.names[
                class_id
            ]


            # =================================
            # DRAW BOUNDING BOX
            # =================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )


            # =================================
            # DISPLAY LABEL
            # =================================

            label = (
                f"{class_name} "
                f"{confidence:.2f}"
            )

            cv2.putText(
                frame,
                label,
                (
                    x1,
                    max(y1 - 10, 20)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )


    # =====================================
    # TOTAL VEHICLES
    # =====================================

    total_vehicles = (
        bicycle_count
        + car_count
        + motorcycle_count
        + bus_count
        + truck_count
    )


    # =====================================
    # RETURN COUNTS
    # =====================================

    counts = {

        "bicycle": bicycle_count,

        "car": car_count,

        "motorcycle": motorcycle_count,

        "bus": bus_count,

        "truck": truck_count,

        "total": total_vehicles
    }


    return frame, counts