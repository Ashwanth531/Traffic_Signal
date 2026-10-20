from ultralytics import YOLO

# Load YOLO model
model = YOLO("../chapter3/yolo11n.pt")

# Detect objects
results = model("../chapter2/traffic.jpg")

# Vehicle class IDs
# 1 = bicycle
# 2 = car
# 3 = motorcycle
# 5 = bus
# 7 = truck
vehicle_classes = [1, 2, 3, 5, 7]

# Confidence threshold
confidence_threshold = 0.50

# Get first result
result = results[0]

# Individual vehicle counters
bicycle_count = 0
car_count = 0
motorcycle_count = 0
bus_count = 0
truck_count = 0

print("\n--- CONFIDENT VEHICLES ---")

for box in result.boxes:

    # Get class ID
    class_id = int(box.cls[0])

    # Get confidence
    confidence = float(box.conf[0])

    # Get class name
    class_name = result.names[class_id]

    # Check vehicle and confidence
    if class_id in vehicle_classes and confidence >= confidence_threshold:

        # Count each vehicle type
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
            f"Vehicle: {class_name} | "
            f"Confidence: {confidence:.2f}"
        )

# Calculate total vehicles
total_vehicles = (
    bicycle_count
    + car_count
    + motorcycle_count
    + bus_count
    + truck_count
)

# Display individual counts
print("\n--- VEHICLE COUNT ---")
print(f"Bicycles    : {bicycle_count}")
print(f"Cars        : {car_count}")
print(f"Motorcycles : {motorcycle_count}")
print(f"Buses       : {bus_count}")
print(f"Trucks      : {truck_count}")

print(f"\nTotal vehicles: {total_vehicles}")