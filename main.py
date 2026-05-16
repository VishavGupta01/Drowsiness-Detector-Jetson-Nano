import cv2
import sys

# ─── Config ────────────────────────────────────────────────
CLOSED_FRAMES = 20     # Consecutive frames without eyes -> alert
# ───────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit()

    # Load OpenCV's built-in pre-trained models from the local directory
    # (Make sure the .xml files are in the same folder as this script)
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier('haarcascade_eye_tree_eyeglasses.xml')

    closed_counter = 0
    blink_counter  = 0
    was_closed     = False

    print("🚀 Drowsiness Detector Started (Headless Mode) 🚀")
    print("Press CTRL+C in the terminal to stop.")
    print("-" * 50)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame. Exiting...")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect faces
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            
            status = "No Face Detected"
            alert = False
            eye_closed = False

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]

                # Detect eyes within the face box
                eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=3)

                # Haar cascades generally cannot detect closed eyes well.
                # If it finds fewer than 2 eyes, we assume they are closed/closing.
                if len(eyes) < 2:
                    eye_closed = True
                else:
                    eye_closed = False

                status = "Face Detected"
                break # Process only the first face found to save CPU

            # ── Blink counting & Drowsiness Logic ────────────────
            if len(faces) > 0:
                if eye_closed:
                    closed_counter += 1
                    status = "Eyes Closing..."
                else:
                    if was_closed and closed_counter < CLOSED_FRAMES:
                        blink_counter += 1   # It was a quick blink
                    closed_counter = 0
                    status = "Awake"
                
                was_closed = eye_closed

                if closed_counter >= CLOSED_FRAMES:
                    alert = True
                    status = "DROWSY!"

            # ── Terminal Output (Replacing Video Window) ──────────
            # We use \r and end="" to overwrite the same line in the terminal
            # instead of spamming a thousand new lines.
            if alert:
                print(f"\r🚨 WARNING: DROWSINESS ALARM TRIGGERED! (Closed for {closed_counter} frames) 🚨".ljust(80), end="")
            else:
                print(f"\rStatus: {status} | Blinks: {blink_counter} | Closed frames: {closed_counter}".ljust(80), end="")

    except KeyboardInterrupt:
        print("\n\n🛑 Script stopped by user.")

    finally:
        cap.release()

if __name__ == "__main__":
    main()
