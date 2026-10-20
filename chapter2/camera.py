import cv2

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cannot access camera")
        break

    height, width, channels = frame.shape

    print("Width:", width, "Height:", height, "Channels:", channels)

    cv2.imshow("Laptop Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()