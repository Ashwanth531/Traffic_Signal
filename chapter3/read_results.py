from ultralytics import YOLO

# Load model
model = YOLO("yolo11n.pt")

# Detect objects
results = model("../chapter2/traffic.jpg")

# Get first image result
result = results[0]

# Print each detected object
for box in result.boxes:

    # Class ID
    class_id = int(box.cls[0])

    # Confidence
    confidence = float(box.conf[0])

    # Class name
    class_name = result.names[class_id]

    print(
        f"Object: {class_name} | "
        f"Confidence: {confidence:.2f} | "
        f"Class ID: {class_id}"
    )