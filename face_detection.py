import cv2
import sys

def detect_faces(source=0):
    """
    Face detection using OpenCV Haar Cascades.
    source: 0 = webcam, or pass an image/video file path as string
    """
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

    # --- Image mode ---
    if isinstance(source, str) and source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        img  = cv2.imread(source)
        if img is None:
            print(f"Could not load image: {source}")
            return

        result = process_frame(img, face_cascade, eye_cascade)
        count  = len(cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                     .detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5))

        print(f"Detected faces — showing result. Press any key to close.")
        cv2.imshow("Face Detection", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # --- Webcam / video mode ---
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open source: {source}")
        return

    print("Face Detection running. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output = process_frame(frame, face_cascade, eye_cascade)
        cv2.imshow("Face Detection  —  Press Q to quit", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def process_frame(frame, face_cascade, eye_cascade):
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray  = cv2.equalizeHist(gray)   # improve detection in varied lighting

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    for (x, y, w, h) in faces:
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 80), 2)
        cv2.putText(frame, "Face", (x, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 80), 2)

        # Detect eyes within face ROI
        roi_gray  = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10, minSize=(20, 20))

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (80, 160, 255), 1)

    # Face count overlay
    label = f"Faces: {len(faces)}"
    cv2.rectangle(frame, (0, 0), (120, 30), (0, 0, 0), -1)
    cv2.putText(frame, label, (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return frame


if __name__ == "__main__":
    # Usage:
    #   python face_detection.py              → webcam
    #   python face_detection.py photo.jpg    → image file
    #   python face_detection.py video.mp4    → video file

    source = sys.argv[1] if len(sys.argv) > 1 else 0
    detect_faces(source)
