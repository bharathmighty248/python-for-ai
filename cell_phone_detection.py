from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt")
camera = cv2.VideoCapture(0)

while camera.isOpened():
    success, frame = camera.read()

    if not success:
        break

    result = model(frame, classes=[67], conf=0.70, verbose=False)[0]

    for box in result.boxes.xyxy:
        coordinates = tuple(box.int().tolist())
        x1, y1, x2, y2 = coordinates

        print("CellPhone Coordinates:", coordinates)
        print("Width:", x2 - x1)
        print("Height:", y2 - y1)

    annotated_frame = result.plot()

    if len(result.boxes) > 0:
        cv2.imwrite("detected_cell_phone.jpg", annotated_frame)

    cv2.imshow("CellPhone Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()