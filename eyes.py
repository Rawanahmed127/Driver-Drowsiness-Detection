"""
Eye extraction using MediaPipe Face Mesh.

Detects facial landmarks to locate the real eye corners.
This helps the system extract eyes even when the head turns or tilts.

Each eye is:
1. Located using facial landmarks.
2. Cropped into a square region.
3. Rotated to make the eye horizontal.
4. Resized to 64x64 pixels for the CNN.
"""

import math                  # Provides mathematical functions such as atan2 and degrees.

import cv2                   # OpenCV: image processing, rotation, and cropping.
import mediapipe as mp        # MediaPipe: detects facial landmarks.
import numpy as np            # NumPy: handles coordinates and mathematical calculations.


IMG = 64
SCALE = 1.7
EYE_CORNERS = [(33, 133), (362, 263)]

# Landmark IDs used to calculate the Eye Aspect Ratio (EAR).
# Each group contains six points around one eye.
EAR_IDS = [
    (33, 160, 158, 133, 153, 144),
    (362, 385, 387, 263, 373, 380)
]


class EyeExtractor:

    def __init__(self):
        # Initialize MediaPipe Face Mesh for facial landmark detection.
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,              # Detect only one face.
            refine_landmarks=False,       # Use the standard facial landmarks.
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5   
        )


    def __call__(self, frame_bgr, gray):
        """
        Detects and extracts both eyes.

        Returns:
            None: if no face is detected.

            Otherwise:
            (eyes, mean_EAR)

            eyes contains:
            - Eye center coordinates.
            - Crop size.
            - Extracted 64x64 eye image.

            mean_EAR is the average Eye Aspect Ratio of both eyes.
        """

        h, w = gray.shape

        # MediaPipe expects an RGB image, so convert the webcam frame
        # from OpenCV's BGR format to RGB.
        res = self.mesh.process(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        )

        # Check whether MediaPipe detected a face.
        if not res.multi_face_landmarks:
            return None

        # Get the facial landmarks of the first detected face.
        lm = res.multi_face_landmarks[0].landmark

        # Convert a landmark ID into pixel coordinates.
        # MediaPipe provides normalized coordinates between 0 and 1.
        # Multiplying by image width and height gives actual pixel positions.
        pt = lambda i: np.array([lm[i].x * w, lm[i].y * h])


        # ---------------- EYE EXTRACTION ----------------

        # Store the extracted eye images and their positions.
        eyes = []

        # Process the left and right eyes using their corner landmarks.
        for a, b in EYE_CORNERS:

            # Get the two eye corners and sort them by horizontal position.
            # This ensures p1 is on the left and p2 is on the right in the image.
            p1, p2 = sorted((pt(a), pt(b)), key=lambda p: p[0])

            center = (p1 + p2) / 2
            width = np.linalg.norm(p2 - p1)
            side = max(SCALE * width, 20)

            # Calculate the eye's rotation angle in degrees.
            # This helps identify how much the eye is tilted.
            angle = math.degrees(
                math.atan2(
                    p2[1] - p1[1],
                    p2[0] - p1[0]
                )
            )

            # Create an affine transformation matrix.
            # It rotates the eye and scales it to fit the 64x64 output image.
            M = cv2.getRotationMatrix2D(
                (float(center[0]), float(center[1])),
                angle,
                IMG / side
            )

            # Adjust the horizontal translation to place the eye
            # in the center of the output image.
            M[0, 2] += IMG / 2 - center[0]

            # Adjust the vertical translation to place the eye
            # in the center of the output image.
            M[1, 2] += IMG / 2 - center[1]

            # Apply the rotation, scaling, and cropping transformation.
            # The final image dimensions are 64x64 pixels.
            crop = cv2.warpAffine(
                gray,
                M,
                (IMG, IMG),
                flags=cv2.INTER_AREA
            )

            # Save the eye's center, crop size, and extracted image.
            eyes.append(
                (
                    (
                        int(center[0]),
                        int(center[1]),
                        int(side)
                    ),
                    crop
                )
            )


        # ---------------- EAR CALCULATION ----------------

        # Store the EAR value calculated for each eye.
        ears = []

        # Calculate EAR separately for the left and right eyes.
        for ids in EAR_IDS:

            # Get the six landmark coordinates around the current eye.
            p = [pt(i) for i in ids]

            # Calculate the Eye Aspect Ratio.
            # The numerator represents the sum of two vertical distances.
            # The denominator represents twice the horizontal eye width.
            # 1e-6 prevents division by zero.
            ears.append(
                (
                    np.linalg.norm(p[1] - p[5]) +
                    np.linalg.norm(p[2] - p[4])
                ) /
                (
                    2 * np.linalg.norm(p[0] - p[3]) + 1e-6
                )
            )


        # Return both extracted eye images and the average EAR.
        # The average EAR combines the measurements of both eyes.
        return eyes, float(np.mean(ears))
