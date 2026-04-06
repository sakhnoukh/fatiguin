import cv2
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gesture_activation.detector import HandDetector
from gesture_activation.classifier import GestureClassifier
from gesture_activation.state_machine import GestureActivationStateMachine
from gesture_activation.constants import (
    STATE_WAITING_FOR_THUMBS_UP,
    STATE_WAITING_FOR_OPEN_PALM,
    STATE_ACTIVE,
    GESTURE_UNKNOWN,
)

from fatigue_detection.eye_detector import EyeDetector
from fatigue_detection.ear import compute_ear
from fatigue_detection.eye_state import EyeClosureTracker
from fatigue_detection.constants import EYE_STATUS_DROWSY


def get_state_color(state):
    if state == STATE_WAITING_FOR_THUMBS_UP:
        return (100, 100, 255)
    elif state == STATE_WAITING_FOR_OPEN_PALM:
        return (0, 255, 255)
    elif state == STATE_ACTIVE:
        return (0, 255, 0)
    return (255, 255, 255)


def draw_ui(frame, state, gesture, message, fps, gesture_counter, hold_frames):
    color = get_state_color(state)

    cv2.putText(frame, f"State: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.putText(frame, f"Detected Gesture: {gesture}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, f"Instruction: {message}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

    # Draw gesture confirmation progress bar
    if state != STATE_ACTIVE:
        progress = min(gesture_counter / hold_frames, 1.0)
        bar_x, bar_y, bar_w, bar_h = 20, 140, 300, 20
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100, 100, 100), 2)
        fill_w = int(bar_w * progress)
        bar_color = (0, 255, 0) if progress >= 1.0 else (0, 200, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
        cv2.putText(frame, f"{gesture_counter}/{hold_frames}", (bar_x + bar_w + 10, bar_y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    cv2.putText(frame, "Press 'q' to quit | 'r' to reset",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    return frame


def draw_fatigue_ui(frame, avg_ear, eye_status, closed_frames):
    # Choose color based on eye status
    if eye_status == EYE_STATUS_DROWSY:
        status_color = (0, 0, 255)
    elif eye_status == "CLOSED":
        status_color = (0, 165, 255)
    else:
        status_color = (0, 255, 0)

    y_offset = 220

    cv2.putText(frame, f"EAR: {avg_ear:.2f}", (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, f"Eye Status: {eye_status}", (20, y_offset + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    cv2.putText(frame, f"Closed Frames: {closed_frames}", (20, y_offset + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    # Flash warning if drowsy
    if eye_status == EYE_STATUS_DROWSY:
        cv2.putText(frame, "!! DROWSINESS DETECTED !!",
                    (20, y_offset + 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

    return frame


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    detector = HandDetector()
    classifier = GestureClassifier()
    state_machine = GestureActivationStateMachine()

    eye_detector = EyeDetector()
    eye_tracker = EyeClosureTracker()

    prev_time = time.time()
    avg_ear = 0.0

    print("Driver Fatigue Detection - Gesture Activation")
    print("Show THUMBS UP then OPEN PALM to activate.")
    print("Press 'q' to quit, 'r' to reset.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        # Flip frame horizontally for a mirror-like view
        frame = cv2.flip(frame, 1)

        # Calculate FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time) if current_time != prev_time else 0
        prev_time = current_time

        gesture = GESTURE_UNKNOWN

        if state_machine.state != STATE_ACTIVE:
            # Gesture activation phase
            results = detector.detect(frame)
            landmarks = detector.get_landmarks(results)
            frame = detector.draw_landmarks(frame, results)
            gesture = classifier.classify(landmarks)
            event = state_machine.update(gesture)
        else:
            # Fatigue monitoring phase
            face_result = eye_detector.detect(frame)
            left_eye, right_eye = eye_detector.get_eye_points(face_result)
            frame = eye_detector.draw_eye_landmarks(frame, face_result)

            if left_eye is not None and right_eye is not None:
                left_ear = compute_ear(left_eye)
                right_ear = compute_ear(right_eye)
                avg_ear = (left_ear + right_ear) / 2.0
                eye_tracker.update(avg_ear)

            frame = draw_fatigue_ui(frame, avg_ear, eye_tracker.status, eye_tracker.closed_frames)

        # Draw UI
        frame = draw_ui(
            frame,
            state_machine.state,
            gesture,
            state_machine.message,
            fps,
            state_machine.gesture_counter,
            state_machine.hold_frames,
        )

        cv2.imshow("Driver Fatigue Detection", frame)

        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('r'):
            state_machine.reset()
            print("System reset.")

    detector.release()
    eye_detector.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
