import cv2
import numpy as np
import imutils

# Start video capture from your default webcam (index 0)
cap = cv2.VideoCapture(2)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

print("Object tracker started. Press 'q' to quit.")

while True:
    # Read a frame from the video stream
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break
    
    # Flip the frame for a more natural feel
    frame = cv2.flip(frame, 1)

    # Convert the frame to the HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define the color range for red (adjust these values as needed)
    # The lower and upper bounds for red in HSV
    lower_red = np.array([0, 100, 100])
    upper_red = np.array([10, 255, 255])
    
    # Create a mask to isolate the red color
    mask = cv2.inRange(hsv, lower_red, upper_red)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # Find contours in the mask
    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    
    # Only proceed if at least one contour was found
    if len(cnts) > 0:
        # Find the largest contour in the mask
        c = max(cnts, key=cv2.contourArea)
        
        # Get the minimum enclosing circle of the largest contour
        ((x, y), radius) = cv2.minEnclosingCircle(c)
        
        # Only proceed if the radius is a certain size
        if radius > 10:
            # Draw the circle and its center
            cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
            cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 255), -1)
            
            # Print the object's position (for tracking)
            print(f"Object detected at: x={int(x)}, y={int(y)}")

    # Display the live video feed
    cv2.imshow("Live Tracker", frame)

    # Break the loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all windows
cap.release()
cv2.destroyAllWindows()