import argparse          
import os                
import sys            
import threading        
import time              
import cv2               
import numpy as np       
from tensorflow import keras 
from eyes import EyeExtractor, IMG

# Event used to prevent multiple alarms from running at the same time.
_alarm_busy = threading.Event()


def _tone(freq):
    """Plays an alarm tone using the specified frequency."""
    try:
        import winsound
        winsound.Beep(freq, 300) 
    except Exception:
        # Use an alternative sound method if winsound is unavailable.
        if sys.platform == "darwin":  # Check if the system is macOS.
            os.system("afplay /System/Library/Sounds/Sosumi.aiff")
        else:
            print("\a", end="", flush=True)  # Produce a terminal bell.


def _alarm_worker():
    """Plays alarm sounds and a voice warning in the background."""
    try:
        # Play alternating high- and low-frequency alarm tones.
        for f in (2000, 1500, 2000, 1500):
            _tone(f)

        try:
            import pyttsx3  # Library used for text-to-speech.

            engine = pyttsx3.init()  # Initialize the speech engine.
            engine.setProperty("rate", 165)  # Set the speaking speed.
            engine.say("Wake up! Wake up!") 
            engine.runAndWait()  # Play the voice warning.
        except Exception as e:
            # Display a message if text-to-speech is unavailable.
            print("Voice unavailable (pip install pyttsx3):", e)

    finally:
        # Mark the alarm as inactive after it finishes.
        _alarm_busy.clear()


def trigger_alarm():
    """Starts the alarm only if another alarm is not already running."""
    if not _alarm_busy.is_set():
        _alarm_busy.set()  # Mark the alarm as active.

        # Run the alarm in a background thread so webcam processing continues.
        threading.Thread(target=_alarm_worker, daemon=True).start()


def main():
    # Define command-line arguments for configuring the program.
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model",
        default="results/eye_state_finetuned.keras"
    )  # Path to the trained CNN model.

    ap.add_argument(
        "--camera",
        type=int,
        default=0
    )  # Webcam index (0 means the default camera).

    ap.add_argument(
        "--closed_secs",
        type=float,
        default=1.5
    )  # Time eyes must remain closed before triggering the alarm.

    args = ap.parse_args()  # Read the arguments provided by the user.


    # Load the trained CNN model.
    model = keras.models.load_model(args.model)

    # Initialize the eye detection and extraction component.
    extractor = EyeExtractor()

    # Open the webcam.
    cap = cv2.VideoCapture(args.camera)

    # Stop the program if the webcam cannot be opened.
    if not cap.isOpened():
        raise SystemExit("Cannot open webcam")


    # Initialize the classification threshold.
    threshold = 0.5

    # Store CNN predictions for open and closed eye calibration.
    open_vals, closed_vals = [], []

    # Track the current calibration mode and its ending time.
    collecting, collect_until = None, 0.0

    # Store the time when continuous eye closure starts.
    closed_since = None

    # Store recent eye-state predictions for PERCLOS calculation.
    history, HIST_LEN = [], 90


    # Main loop: continuously capture and process webcam frames.
    while True:

        # Capture one frame from the webcam.
        ok, frame = cap.read()

        # Stop if the frame cannot be captured.
        if not ok:
            break

        # Convert the captured frame from BGR to grayscale.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect and extract the eye regions.
        found = extractor(frame, gray)

        # Set default display values for frames without detected eyes.
        state_text, color, now = "no face", (200, 200, 200), time.time()


        # Continue processing if the eye extractor finds the eyes.
        if found:

            # Get the detected eye images and Eye Aspect Ratio.
            eyes, ear = found

            # Process and display each detected eye.
            for i, ((cx, cy, side), c) in enumerate(eyes):

                # Draw a rectangle around the detected eye.
                cv2.rectangle(
                    frame,
                    (cx - side // 2, cy - side // 2),
                    (cx + side // 2, cy + side // 2),
                    (0, 255, 255),
                    1
                )

                # Calculate the position of the eye crop in the top-right corner.
                x0 = frame.shape[1] - (IMG + 5) * (i + 1)

                # Display the extracted grayscale eye image.
                # This is the image supplied to the CNN.
                frame[5:5 + IMG, x0:x0 + IMG] = cv2.cvtColor(
                    c, cv2.COLOR_GRAY2BGR
                )


            # Prepare the extracted eye images as a NumPy batch.
            # float32 is used for CNN input, and None adds the grayscale channel.
            batch = np.array(
                [c for _, c in eyes],
                dtype=np.float32
            )[..., None]

            # Run the CNN and calculate the average predicted probability
            # that the eyes are open.
            p_open = float(model.predict(batch, verbose=0).mean())


            # ---------------- CALIBRATION ----------------

            # Collect predictions for two seconds during calibration.
            if collecting and now < collect_until:

                # Store predictions in the correct calibration list.
                (open_vals if collecting == "o" else closed_vals).append(p_open)

            elif collecting:

                # Stop collecting when the calibration time expires.
                collecting = None

                # Calculate a new threshold if both eye states were calibrated.
                if open_vals and closed_vals:

                    # Use the midpoint between the two median predictions.
                    threshold = (
                        np.median(open_vals) + np.median(closed_vals)
                    ) / 2

                    # Display the calibration results.
                    print(
                        f"Calibrated: open~{np.median(open_vals):.2f} "
                        f"closed~{np.median(closed_vals):.2f} "
                        f"-> threshold {threshold:.2f}"
                    )

                else:
                    # Ask the user to calibrate the missing eye state.
                    print(
                        "One side calibrated; now do the other "
                        "(o = open, c = closed)."
                    )


            # ---------------- EYE CLASSIFICATION ----------------

            # Classify the eyes using the current threshold.
            is_closed = p_open < threshold

            # Add the latest prediction and keep only the last 90 observations.
            history = (history + [is_closed])[-HIST_LEN:]

            # Prepare the eye-state information for display.
            state_text = (
                f"{'CLOSED' if is_closed else 'OPEN'}  "
                f"P(open)={p_open:.2f}  "
                f"thr={threshold:.2f}  "
                f"EAR={ear:.2f}"
            )

            # Use red for closed eyes and green for open eyes.
            color = (0, 0, 255) if is_closed else (0, 200, 0)


            # ---------------- DROWSINESS DETECTION ----------------

            # Record the starting time of continuous eye closure.
            # Reset the timer immediately when the eyes open.
            closed_since = (closed_since or now) if is_closed else None

            # Check whether the eyes have remained closed for the required duration.
            if closed_since and now - closed_since >= args.closed_secs:

                # Display a drowsiness warning on the webcam frame.
                cv2.putText(
                    frame,
                    "DROWSY! WAKE UP!",
                    (30, 110),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1.6,
                    (0, 0, 255),
                    4
                )

                # Trigger the sound and voice alarm.
                trigger_alarm()


        else:
            # Reset the closure timer and prediction history if eyes are not detected.
            closed_since, history = None, []


        # ---------------- PERCLOS CALCULATION ----------------

        # Calculate the proportion of recent predictions classified as closed.
        perclos = np.mean(history) if history else 0.0


        # Display the current eye state and CNN prediction.
        cv2.putText(
            frame,
            state_text,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        # Display the PERCLOS percentage.
        cv2.putText(
            frame,
            f"PERCLOS: {perclos:.0%}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )


        # Display the current calibration status, if calibration is active.
        if collecting:
            cv2.putText(
                frame,
                f"calibrating {'OPEN' if collecting == 'o' else 'CLOSED'} eyes...",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )


        # Show the processed webcam frame in an OpenCV window.
        cv2.imshow("Driver drowsiness detection (q = quit)", frame)


        # Read keyboard input from the webcam window.
        k = cv2.waitKey(1) & 0xFF

        # Press Q to exit the program.
        if k == ord("q"):
            break

        # Press O for open-eye calibration or C for closed-eye calibration.
        elif k in (ord("o"), ord("c")):

            # Start a two-second calibration session.
            collecting, collect_until = chr(k), time.time() + 2.0

            # Clear the previous samples for the selected calibration category.
            (open_vals if k == ord("o") else closed_vals).clear()

        # Press R to reset the threshold and calibration data.
        elif k == ord("r"):
            threshold, open_vals, closed_vals = 0.5, [], []


    # ---------------- CLEANUP ----------------

    # Release the webcam resource.
    cap.release()

    # Close all OpenCV display windows.
    cv2.destroyAllWindows()


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()
