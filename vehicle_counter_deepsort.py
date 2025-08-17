import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

# Load YOLO model
model = YOLO('yolov8n.pt')

video_path = 'traffic.mov'
cap = cv2.VideoCapture(video_path)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('output_vehicle_counting.mp4', fourcc, fps, (width, height + 150))

conf_threshold = 0.3
iou_threshold = 0.5

vehicle_classes = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

# Counting variables
total_vehicles = 0
left_lane_count = 0
right_lane_count = 0
counted_ids = set()

track_history = defaultdict(lambda: [])

lane_divider_x = width // 2
lane_tolerance = 50

cv2.namedWindow('Vehicle Detection', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Vehicle Detection', 1200, 800)

frame_count = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame_count += 1

    results = model.track(frame, persist=True, 
                         conf=conf_threshold, 
                         iou=iou_threshold,
                         classes=list(vehicle_classes.keys()),
                         verbose=False)

    if results[0].boxes is not None and results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy()
        class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

        for box, track_id, conf, class_id in zip(boxes, track_ids, confidences, class_ids):
            if class_id in vehicle_classes:
                x1, y1, x2, y2 = box.astype(int)

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                track_history[track_id].append((center_x, center_y))

                if len(track_history[track_id]) > 10:
                    track_history[track_id] = track_history[track_id][-10:]

                if track_id not in counted_ids and len(track_history[track_id]) > 3:
                    if center_x < lane_divider_x - lane_tolerance:
                        left_lane_count += 1
                        total_vehicles += 1
                        counted_ids.add(track_id)
                    elif center_x > lane_divider_x + lane_tolerance:
                        right_lane_count += 1
                        total_vehicles += 1
                        counted_ids.add(track_id)

                # Draw bounding box (no trails/paths)
                vehicle_type = vehicle_classes[class_id]

                # Different colors for different lanes
                if center_x < lane_divider_x:
                    color = (0, 255, 0) 
                else:
                    color = (0, 0, 255)  

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                # Draw vehicle label
                label = f'{vehicle_type.upper()}'
                cv2.putText(frame, label, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Draw lane divider line
    cv2.line(frame, (lane_divider_x, 0), (lane_divider_x, height), (255, 255, 0), 3)
    cv2.putText(frame, 'LANE DIVIDER', (lane_divider_x - 80, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    panel_height = 150
    panel = np.zeros((panel_height, width, 3), dtype=np.uint8)

    cv2.putText(panel, f'TOTAL VEHICLES: {total_vehicles}', (50, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)

    # Left Lane Count  
    cv2.putText(panel, f'LEFT LANE: {left_lane_count}', (50, 80), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    # Right Lane Count
    cv2.putText(panel, f'RIGHT LANE: {right_lane_count}', (50, 120), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    final_frame = np.vstack([frame, panel])
    out.write(final_frame)

    cv2.imshow('Vehicle Detection', final_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Total Vehicles: {total_vehicles}")
print(f"Left Lane Vehicles: {left_lane_count}")
print(f"Right Lane Vehicles: {right_lane_count}")
