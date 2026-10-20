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

# =========================================
# VIDEO PATH
# =========================================
video_path = os.path.join(
    current_folder,
    "..",
    "chapter2",
    "traffic.mp4"
)

# Convert paths to absolute paths
model_path = os.path.abspath(model_path)
video_path = os.path.abspath(video_path)

print("Model path :", model_path)
print("Video path :", video_path)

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
# OPEN VIDEO
# =========================================
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("ERROR: Could not open video!")
    exit()

print("\nVideo opened successfully!")
print("Press Q to quit.")

# =========================================
# GET VIDEO SIZE
# =========================================
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Video width  :", frame_width)
print("Video height :", frame_height)

# =========================================
# COUNTING LINE
# =========================================
# Horizontal line at 50% of video height
counting_line_y = frame_height // 2

print("Counting line Y position:", counting_line_y)

# =========================================
# TRACKING DATA
# =========================================
# Stores previous center Y position of each vehicle
previous_positions = {}

# Stores vehicles that have already crossed the line
counted_ids = set()

# =========================================
# VEHICLE COUNTERS
# =========================================
bicycle_count = 0
car_count = 0
motorcycle_count = 0
bus_count = 0
truck_count = 0

# =========================================
# PROCESS VIDEO
# =========================================
while True:

    # Read frame
    success, frame = cap.read()

    if not success:
        print("\nVideo finished.")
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

    result = results[0]

    # =====================================
    # DRAW COUNTING LINE
    # =====================================
    cv2.line(
        frame,
        (0, counting_line_y),
        (frame_width, counting_line_y),
        (255, 0, 0),
        3
    )

    # Display line information
    cv2.putText(
        frame,
        "COUNTING LINE",
        (20, counting_line_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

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

            if class_id not in vehicle_classes:
                continue

            # Vehicle name
            class_name = result.names[class_id]

            # Bounding box
            x1, y1, x2, y2 = box

            # =================================
            # CALCULATE VEHICLE CENTER
            # =================================
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Draw center point
            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

            # =================================
            # CHECK IF VEHICLE CROSSED LINE
            # =================================
            if track_id in previous_positions:

                previous_y = previous_positions[track_id]

                # Vehicle moving TOP -> BOTTOM
                if (
                    previous_y < counting_line_y
                    and center_y >= counting_line_y
                    and track_id not in counted_ids
                ):

                    # Mark vehicle as counted
                    counted_ids.add(track_id)

                    # Increase correct counter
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
                        f"COUNTED -> "
                        f"ID: {track_id} | "
                        f"Type: {class_name} | "
                        f"Confidence: {confidence:.2f}"
                    )

            # =================================
            # SAVE CURRENT POSITION
            # =================================
            previous_positions[track_id] = center_y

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
            # DRAW ID + VEHICLE NAME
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
        f"Total Counted: {total_vehicles}",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    # =========================================
    # SHOW VIDEO
    # =========================================
    cv2.imshow(
        "Traffic Vehicle Counting",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# =========================================
# RELEASE RESOURCES
# =========================================
cap.release()
cv2.destroyAllWindows()

# =========================================
# FINAL RESULT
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