import cv2
import numpy as np
import pyrealsense2 as rs
import imutils

# --- CONFIGURATION ---
KNOWN_PLATE_WIDTH = 100.0  # The known width of the plate in mm for comparison
KNOWN_PLATE_HEIGHT = 100.0 # The known height of the plate in mm for comparison
TOLERANCE_MM = 5.0         # Dimensional tolerance in mm

# --- SETUP: CAMERA PIPELINE ---
pipeline = rs.pipeline()
config = rs.config()

# Enable streams for both color and depth
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# Start the pipeline
pipeline.start(config)

print("RealSense dimensional checker started. Press 'q' to quit.")

while True:
    # Wait for a new set of frames from the camera
    frames = pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()

    if not depth_frame or not color_frame:
        continue

    # Convert frames to numpy arrays
    depth_image = np.asanyarray(depth_frame.get_data())
    color_image = np.asanyarray(color_frame.get_data())
    
    # Get the dimensions of the frame
    frame_h, frame_w, _ = color_image.shape
    
    # Get the depth and distance to the center of the frame
    center_x, center_y = int(frame_w / 2), int(frame_h / 2)
    distance_to_center = depth_frame.get_distance(center_x, center_y)

    # Preprocessing for object detection (color filtering)
    hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)
    lower_red = np.array([0, 100, 100])
    upper_red = np.array([10, 255, 255])
    mask = cv2.inRange(hsv, lower_red, upper_red)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # Find contours in the mask
    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    
    output_text = "Waiting for plate..."
    result_color = (0, 0, 255)
    
    if len(cnts) > 0:
        c = max(cnts, key=cv2.contourArea)
        ((x, y), radius) = cv2.minEnclosingCircle(c)
        
        if radius > 10:
            center_x, center_y = int(x), int(y)
            distance_to_object = depth_frame.get_distance(center_x, center_y)
            
            bbox = cv2.minAreaRect(c)
            (w_pixels, h_pixels) = (bbox[1][0], bbox[1][1])
            
            focal_length_x = 600
            focal_length_y = 600
            
            width_mm = (w_pixels * distance_to_object) / focal_length_x
            height_mm = (h_pixels * distance_to_object) / focal_length_y
            
            is_dim_defective = abs(width_mm - KNOWN_PLATE_WIDTH) > TOLERANCE_MM or abs(height_mm - KNOWN_PLATE_HEIGHT) > TOLERANCE_MM

            if is_dim_defective:
                output_text = "DEFECT DETECTED!"
                result_color = (0, 0, 255)
            else:
                output_text = "Plate is OK."             
                result_color = (0, 255, 0)
            
            cv2.circle(color_image, (center_x, center_y), int(radius), result_color, 2)
            cv2.putText(color_image, f"Distance: {distance_to_object:.2f}m", (center_x - 50, center_y - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(color_image, f"Dims: {width_mm:.1f}x{height_mm:.1f}mm", (center_x - 50, center_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow("RealSense Dimensional Checker", color_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

pipeline.stop()
cv2.destroyAllWindows()