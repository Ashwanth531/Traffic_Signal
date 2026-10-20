from ultralytics import YOLO
import cv2
import os

# Import signal timing function
from signal_timing import calculate_signal_timing


# =========================================
# GET CURRENT CHAPTER 5 FOLDER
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


# =========================================
# VIDEO PATH
# =========================================
video_path = os.path.join(
    current_folder,
    "..",
    "chapter2",
    "traffic.mp4"
)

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
confidence_threshold = 0.10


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
    print("ERROR: Could not open traffic video!")
    exit()

print("\nTraffic video opened successfully!")
print("Press Q to quit.")


# =========================================
# PROCESS VIDEO
# =========================================
while True:

    # Read video frame
    success, frame = cap.read()

    if not success:
        print("\nVideo finished.")
        break


    # =====================================
    # YOLO DETECTION
    # =====================================
    results = model(
        frame,
        conf=confidence_threshold,
        classes=vehicle_classes,
        verbose=False
    )

    result = results[0]


    # =====================================
    # CURRENT VEHICLE COUNTS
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

            # Get class ID
            class_id = int(box.cls[0])

            # Get confidence
            confidence = float(box.conf[0])

            # Check vehicle class
            if class_id not in vehicle_classes:
                continue


            # =================================
            # COUNT VEHICLE TYPE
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


            # Get vehicle name
            class_name = result.names[class_id]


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
            # DISPLAY VEHICLE + CONFIDENCE
            # =================================
            label = f"{class_name} {confidence:.2f}"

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
    # TOTAL CURRENT VEHICLES
    # =========================================
    total_vehicles = (
        bicycle_count
        + car_count
        + motorcycle_count
        + bus_count
        + truck_count
    )


    # =========================================
    # CALL SIGNAL TIMING FUNCTION
    # =========================================
    traffic_density, green_time = calculate_signal_timing(
        total_vehicles
    )


    # =========================================
    # DISPLAY VEHICLE COUNTS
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


    # =========================================
    # DISPLAY TOTAL
    # =========================================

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
    # DISPLAY TRAFFIC DENSITY
    # =========================================

    cv2.putText(
        frame,
        f"Traffic Density: {traffic_density}",
        (20, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )


    # =========================================
    # DISPLAY SIGNAL TIMING
    # =========================================

    cv2.putText(
        frame,
        f"Recommended Green Time: {green_time} sec",
        (20, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 0),
        2
    )


    # =========================================
    # DISPLAY VIDEO
    # =========================================

    cv2.imshow(
        "Traffic Video - Density and Signal Timing",
        frame
    )


    # =========================================
    # PRESS Q TO QUIT
    # =========================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =========================================
# RELEASE VIDEO
# =========================================
cap.release()

cv2.destroyAllWindows()

print("\nTraffic video processing stopped.")