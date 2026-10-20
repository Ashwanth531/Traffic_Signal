from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")

# Detect objects in traffic image
results = model("../chapter2/traffic.jpg")

# Display the result
results[0].show()