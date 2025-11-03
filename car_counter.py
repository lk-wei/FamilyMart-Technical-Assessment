import cv2
from ultralytics import YOLO

# --- Configuration ---
VIDEO_PATH = 'test_video.mp4'
MODEL_PATH = 'yolov8s.pt'  # Path to model
MIN_CONFIDENCE = 0.50
CAR_CLASS_ID = 2

# --- Video and Model Setup ---
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
COUNTING_LINE_X = int(frame_width * 0.5)

model = YOLO(MODEL_PATH)

# --- Counters ---
car_count = 0
counted_ids = set()
track_prev_positions = {}

while True:
    ret, frame = cap.read()
    if not ret:
        print("End of video stream or error.")
        break

    # Run YOLO tracking
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

    # Draw the line
    cv2.line(frame, (COUNTING_LINE_X, 0), (COUNTING_LINE_X, frame_height), (0, 0, 255), 2)

    if len(results) > 0 and results[0].boxes.id is not None:
        detections = results[0].boxes

        for box_coords, track_id_tensor, cls, conf in zip(
            detections.xyxy, detections.id, detections.cls, detections.conf
        ):
            track_id = int(track_id_tensor.item())
            if int(cls) == CAR_CLASS_ID and conf > MIN_CONFIDENCE:
                x1, y1, x2, y2 = box_coords.int().tolist()
                curr_x = (x1 + x2) // 2

                # Draw detection
                label = f"Car ID: {track_id}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # --- Crossing Detection ---
                if track_id in track_prev_positions:
                    prev_x = track_prev_positions[track_id]
                    print(f"ID {track_id}: prev_x={prev_x}, curr_x={curr_x}, line={COUNTING_LINE_X}")

                    if track_id not in counted_ids:
                        # Left → Right
                        if prev_x < COUNTING_LINE_X <= curr_x:
                            car_count += 1
                            counted_ids.add(track_id)
                            print(f"✅ Car {track_id} counted (L->R)")

                        # Right → Left
                        elif prev_x > COUNTING_LINE_X >= curr_x:
                            car_count += 1
                            counted_ids.add(track_id)
                            print(f"✅ Car {track_id} counted (R->L)")

                track_prev_positions[track_id] = curr_x

    # Draw the counts
    # cv2.putText(frame, f"L->R Count: {left_to_right_count}", (50, 50),
    #             cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    # cv2.putText(frame, f"R->L Count: {right_to_left_count}", (50, 100),
    #             cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Count: {car_count}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Car Counter (Two-Way)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print(f"--- Final Count: {car_count} ---")
cap.release()
cv2.destroyAllWindows()
