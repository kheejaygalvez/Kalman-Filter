# Kalman Filter (algorithm) will help us make smooth, predictive estimates of motion
# even when the object is moving fast or briefly lost from view.

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Initialize Kalman Filter
kalman = cv2.KalmanFilter(4, 2)

kalman.transitionMatrix = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
], np.float32)
kalman.measurementMatrix = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0]
], np.float32)

kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5

# Start webcam feed
cap = cv2.VideoCapture(0)

# Store actual and predicted motion paths
measured_pts = []
predicted_pts = []

# Define the red color to track
lower_color = np.array([0, 150, 70])
upper_color = np.array([10, 255, 255])

while True:
    # Take a picture (frame) from the camera.
    ret, frame = cap.read()
    if not ret:
        break

    # Convert the original color type to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Find only red parts of the picture.
    mask = cv2.inRange(hsv, lower_color, upper_color)

    # Find the shapes (outlines) of red things.
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Pick the biggest red shape (so it tracks one thing).
        c = max(contours, key=cv2.contourArea)
        (x, y, w, h) = cv2.boundingRect(c)
        cx, cy = x + w // 2, y + h // 2  # center point of red object

        # Locate where the object really is
        measured = np.array([[np.float32(cx)], [np.float32(cy)]])
        kalman.correct(measured)
        measured_pts.append((cx, cy))
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)  # draw red dot

    # The model will predict where the object will move next.
    predicted = kalman.predict()
    px, py = int(predicted[0]), int(predicted[1])
    predicted_pts.append((px, py))
    cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)  # draw green dot

    # Draw lines showing where the real and guessed points moved over time.
    for i in range(1, len(measured_pts)):
        cv2.line(frame, measured_pts[i - 1], measured_pts[i], (0, 0, 255), 2)
    for i in range(1, len(predicted_pts)):
        cv2.line(frame, predicted_pts[i - 1], predicted_pts[i], (0, 255, 0), 2)

    # Write a label to explain the colors.
    cv2.putText(frame, 'Red = Measured | Green = Kalman Predicted',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow("Kalman Filter Motion Tracking", frame)

    # Press ESC key to stop the program.
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Close the camera and windows when done.
cap.release()
cv2.destroyAllWindows()

# Show a graph of real vs predicted movement.
if measured_pts and predicted_pts:
    time = range(len(measured_pts))
    measured_x, measured_y = zip(*measured_pts)
    predicted_x, predicted_y = zip(*predicted_pts)
    # plt.figure()
    # plt.plot(measured_x, measured_y, 'r-', label='Measured')
    # plt.plot(predicted_x, predicted_y, 'g-', label='Kalman Predicted')
    # plt.legend()
    # plt.title("Motion Trajectories: Raw vs Kalman Filtered")
    # plt.gca().invert_yaxis()  # flip Y so it matches the camera view
    # plt.show()

    # X and Y position over time
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(time, measured_x, 'r-', label='Measured X')
    plt.plot(time, predicted_x, 'g-', label='Predicted X (Kalman)')
    plt.legend()
    plt.title("Kalman Filter Smoothing Effect — X and Y Over Time")
    plt.ylabel("X Position")

    plt.subplot(2, 1, 2)
    plt.plot(time, measured_y, 'r-', label='Measured Y')
    plt.plot(time, predicted_y, 'g-', label='Predicted Y (Kalman)')
    plt.legend()
    plt.xlabel("Frame (Time)")
    plt.ylabel("Y Position")
    plt.tight_layout()
    plt.show()

    # Measurement Error Over Time
    errors = [np.linalg.norm(np.array(m) - np.array(p)) for m, p in zip(measured_pts, predicted_pts)]

    plt.figure(figsize=(8, 4))
    plt.plot(errors, 'b-', label='Prediction Error (Distance)')
    plt.title("Kalman Filter Error Over Time")
    plt.xlabel("Frame ( as Time)")
    plt.ylabel("Distance Error (pixels)")
    plt.legend()
    plt.show()

    # Scatter Comparison
    plt.figure(figsize=(6, 6))
    plt.scatter(*zip(*measured_pts), c='r', s=10, label='Measured (Noisy)')
    plt.scatter(*zip(*predicted_pts), c='g', s=10, label='Kalman Predicted')
    plt.title("Measured vs Kalman-Predicted Positions")
    plt.legend()
    plt.gca().invert_yaxis()
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.show()


