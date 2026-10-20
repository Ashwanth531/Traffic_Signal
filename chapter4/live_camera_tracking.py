from ultralytics import YOLO
import cv2
import os

# =========================================
# GET CURRENT CHAPTER 4 FOLDER
# =========================================
current_folder = os.path.dirname(os.path.abspath(__file__))

# =========================================
# MODEL PATH
# =========================================
model_path = os.path.join(
    current_folder,
    "..",
    "chapter3",
    "yolo11n.pt"
)

model_path = os.path.abspath(model_path)

print("Model path :", model_path)

# =========================================
# LOAD YOLO MODEL
# =========================================
model = YOLO(model_path)

# =========================================
# CONFIDENCE THRESHOLD
# =========================================
confidence_threshold = 0.30

# =========================================
# VEHICLE CLASS IDs
# =========================================
# 1 = bicycle
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck

vehicle_classes = [1, 2, 3, 5, 7]

# =========================================
# OPEN LAPTOP CAMERA
# =========================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open laptop camera!")
    exit()

print("\nLaptop camera opened successfully!")
print("Press Q to quit.")

# =========================================
# VEHICLE COUNTERS
# =========================================
bicycle_count = 0
car_count = 0
motorcycle_count = 0
bus_count = 0
truck_count = 0

# =========================================
# UNIQUE VEHICLE IDs
# =========================================
counted_ids = set()

# =========================================
# PROCESS CAMERA FRAMES
# =========================================
while True:

    # Read camera frame
    success, frame = cap.read()

    if not success:
        print("ERROR: Could not read camera frame!")
        break

    # =====================================
    # YOLO TRACKING
    # =====================================
    results = model.track(
        frame,
        persist=True,
        conf=confidence_threshold,
        classes=vehicle_classes,
        tracker="bytetrack.yaml",
        verbose=False
    )

    # Get first result
    result = results[0]

    # =====================================
    # CHECK TRACKING IDs
    # =====================================
    if (
        result.boxes is not None
        and result.boxes.id is not None
    ):

        # Get tracking IDs
        track_ids = (
            result.boxes.id
            .int()
            .cpu()
            .tolist()
        )

        # Get class IDs
        class_ids = (
            result.boxes.cls
            .int()
            .cpu()
            .tolist()
        )

        # Get confidence values
        confidences = (
            result.boxes.conf
            .cpu()
            .tolist()
        )

        # Get bounding boxes
        coordinates = (
            result.boxes.xyxy
            .int()
            .cpu()
            .tolist()
        )

        # =================================
        # PROCESS EACH VEHICLE
        # =================================
        for track_id, class_id, confidence, box in zip(
            track_ids,
            class_ids,
            confidences,
            coordinates
        ):

            # Make sure it is a vehicle
            if class_id not in vehicle_classes:
                continue

            # Get vehicle name
            class_name = result.names[class_id]

            # =================================
            # COUNT UNIQUE VEHICLE
            # =================================
            if track_id not in counted_ids:

                counted_ids.add(track_id)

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

                print(
                    f"New vehicle -> "
                    f"ID: {track_id} | "
                    f"Type: {class_name} | "
                    f"Confidence: {confidence:.2f}"
                )

            # =================================
            # GET BOUNDING BOX
            # =================================
            x1, y1, x2, y2 = box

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
            # DISPLAY ID + VEHICLE NAME
            # =================================
            label = (
                f"ID: {track_id} "
                f"{class_name} "
                f"{confidence:.2f}"
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # =========================================
    # TOTAL VEHICLES
    # =========================================
    total_vehicles = (
        bicycle_count
        + car_count
        + motorcycle_count
        + bus_count
        + truck_count
    )

    # =========================================
    # DISPLAY COUNTS
    # =========================================

    cv2.putText(
        frame,
        f"Bicycles: {bicycle_count}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Cars: {car_count}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Motorcycles: {motorcycle_count}",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Buses: {bus_count}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Trucks: {truck_count}",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Total Vehicles: {total_vehicles}",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # =========================================
    # DISPLAY CAMERA
    # =========================================
    cv2.imshow(
        "Live Traffic Vehicle Tracking",
        frame
    )

    # =========================================
    # PRESS Q TO QUIT
    # =========================================
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =========================================
# RELEASE CAMERA
# =========================================
cap.release()

cv2.destroyAllWindows()

# =========================================
# FINAL COUNTS
# =========================================
print("\n================================")
print("FINAL VEHICLE COUNT")
print("================================")
print("Bicycles    :", bicycle_count)
print("Cars        :", car_count)
print("Motorcycles :", motorcycle_count)
print("Buses       :", bus_count)
print("Trucks      :", truck_count)
print("Total       :", total_vehicles)
print("================================")