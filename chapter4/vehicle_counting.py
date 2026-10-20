from ultralytics import YOLO
import cv2
import os

# Get current chapter4 folder
current_folder = os.path.dirname(os.path.abspath(__file__))

# Create model path
model_path = os.path.join(
    current_folder,
    "..",
    "chapter3",
    "yolo11n.pt"
)

# Create image path
image_path = os.path.join(
    current_folder,
    "..",
    "chapter2",
    "traffic.jpg"
)

# Convert paths to absolute paths
model_path = os.path.abspath(model_path)
image_path = os.path.abspath(image_path)

print("Model path :", model_path)
print("Image path :", image_path)

# Load YOLO model
model = YOLO(model_path)

# Confidence threshold
confidence_threshold = 0.30

# Detect objects
results = model(
    image_path,
    conf=confidence_threshold
)

# Check result
if len(results) == 0:
    print("ERROR: YOLO did not return any results!")
    exit()

# Get first result
result = results[0]

# Use the image loaded by YOLO
image = result.orig_img.copy()

# Vehicle class IDs
# 1 = bicycle
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck
vehicle_classes = [1, 2, 3, 5, 7]

# Individual counters
bicycle_count = 0
car_count = 0
motorcycle_count = 0
bus_count = 0
truck_count = 0

print("\n--- CONFIDENT VEHICLES ---")

# Process every detected object
for box in result.boxes:

    # Get class ID
    class_id = int(box.cls[0])

    # Get confidence
    confidence = float(box.conf[0])

    # Get class name
    class_name = result.names[class_id]

    # Check vehicle and confidence
    if class_id in vehicle_classes and confidence >= confidence_threshold:

        # Count vehicle type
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

        # Print vehicle information
        print(
            f"Vehicle: {class_name} | "
            f"Confidence: {confidence:.2f}"
        )

        # Get bounding box coordinates
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Draw bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Draw vehicle name and confidence
        cv2.putText(
            image,
            f"{class_name} {confidence:.2f}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

# Calculate total vehicles
total_vehicles = (
    bicycle_count
    + car_count
    + motorcycle_count
    + bus_count
    + truck_count
)

# Display counts

cv2.putText(
    image,
    f"Bicycles: {bicycle_count}",
    (20, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 255),
    2
)

cv2.putText(
    image,
    f"Cars: {car_count}",
    (20, 60),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 255),
    2
)

cv2.putText(
    image,
    f"Motorcycles: {motorcycle_count}",
    (20, 90),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 255),
    2
)

cv2.putText(
    image,
    f"Buses: {bus_count}",
    (20, 120),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 255),
    2
)

cv2.putText(
    image,
    f"Trucks: {truck_count}",
    (20, 150),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 255),
    2
)

cv2.putText(
    image,
    f"Total Vehicles: {total_vehicles}",
    (20, 190),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 0, 255),
    2
)

# Show image
cv2.imshow(
    "Traffic Vehicle Counting",
    image
)

# Wait for key
cv2.waitKey(0)

# Close window
cv2.destroyAllWindows()