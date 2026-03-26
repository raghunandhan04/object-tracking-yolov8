from ultralytics import YOLO
import cv2
import math

model = YOLO("yolov8n.pt")

# ✅ CHANGED TO HD INPUT (ONLY CHANGE)
cap = cv2.VideoCapture("input_hd.mp4")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    "output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

start_frame = int(fps * 5)

tracker = None
tracking = False
last_box = None

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # BEFORE 5 sec
    if frame_count < start_frame:
        cv2.imshow("Final Tracking", frame)
        out.write(frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # DETECTION
    if not tracking:
        results = model(frame)

        best_box = None
        min_distance = float("inf")

        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])

                if conf < 0.25:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1

                if w > width * 0.25 or h > height * 0.25:
                    continue

                # dynamic aspect ratio
                ratio = w / float(h)
                if frame_count < start_frame + int(fps * 5):
                    if ratio < 0.3 or ratio > 2.5:
                        continue
                else:
                    if ratio < 0.6 or ratio > 1.4:
                        continue

                obj_y = (y1 + y2) // 2
                if obj_y < height * 0.5:
                    continue

                distance = abs(obj_y - height * 0.7)

                if distance < min_distance:
                    min_distance = distance
                    best_box = (x1, y1, x2, y2)

        if best_box:
            x1, y1, x2, y2 = best_box

            tracker = cv2.legacy.TrackerCSRT_create()
            tracker.init(frame, (x1, y1, x2 - x1, y2 - y1))

            tracking = True
            last_box = (x1, y1, x2 - x1, y2 - y1)

    # TRACKING
    else:
        success, box = tracker.update(frame)

        if success:
            x, y, w, h = map(int, box)
            last_box = (x, y, w, h)

            if frame_count % 10 == 0:
                results = model(frame)

                for r in results:
                    for det in r.boxes:
                        conf = float(det.conf[0])
                        if conf < 0.4:
                            continue

                        dx1, dy1, dx2, dy2 = map(int, det.xyxy[0])
                        dw = dx2 - dx1
                        dh = dy2 - dy1

                        if abs(dx1 - x) < 50 and abs(dy1 - y) < 50:
                            x, y, w, h = dx1, dy1, dw, dh
                            tracker = cv2.legacy.TrackerCSRT_create()
                            tracker.init(frame, (x, y, w, h))
                            last_box = (x, y, w, h)

            padding = 10

            x_new = max(0, x - padding)
            y_new = max(0, y - padding)
            w_new = min(width - x_new, w + 2 * padding)
            h_new = min(height - y_new, h + 2 * padding)

            cv2.rectangle(frame,
                          (x_new, y_new),
                          (x_new + w_new, y_new + h_new),
                          (0, 255, 0), 1)

            cv2.putText(frame, "Tyre Tracking",
                        (x_new, y_new - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 1)

        else:
            tracking = False
            tracker = None

    cv2.imshow("Final Tracking", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()