import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLOv12n model
model = YOLO('yolo12n.pt')

# Open webcam
cap = cv2.VideoCapture(0)

# Define restricted zone (polygon points - you can modify these coordinates)
# Example: center area of frame
restricted_zone = np.array([[200, 150], [440, 150], [440, 390], [200, 390]])

def point_in_polygon(point, polygon):
    """Check if point is inside polygon"""
    return cv2.pointPolygonTest(polygon, point, False) >= 0

print("Starting Virtual Fence...")
print("Press 'q' to quit")

alarm_active = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame, verbose=False)

    # Draw restricted zone
    cv2.polylines(frame, [restricted_zone], True, (0, 255, 255), 2)
    cv2.fillPoly(frame.copy(), [restricted_zone], (0, 255, 255))
    overlay = frame.copy()
    cv2.fillPoly(overlay, [restricted_zone], (0, 255, 255))
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

    alarm_active = False

    # Check detections
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Filter for person class (class 0)
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # Get center point of detected person
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                # Check if person is in restricted zone
                if point_in_polygon((center_x, center_y), restricted_zone):
                    alarm_active = True
                    # Draw red box for intruder
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    cv2.putText(frame, "INTRUDER!", (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                else:
                    # Draw green box for safe
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cv2.circle(frame, (center_x, center_y), 5, (255, 0, 0), -1)

    # Show alarm
    if alarm_active:
        cv2.putText(frame, "ALARM! RESTRICTED AREA BREACH!", (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        # Flash effect
        cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 10)

    cv2.imshow('Virtual Fence', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
