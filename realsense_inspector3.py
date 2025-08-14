import cv2
import numpy as np
import pyrealsense2 as rs
import imutils
from imutils import perspective, contours

# --- CONFIGURATION ---
KNOWN_PLATE_WIDTH = 50.0  # The known width of the plate in mm
KNOWN_PLATE_HEIGHT = 50.0 # The known height of the plate in mm
TOLERANCE_MM = 1.0        # Dimensional tolerance in mm
TOLERANCE_PIXELS = 500    # Surface defect tolerance in pixels

# --- HELPER FUNCTIONS ---
def get_dimensions_from_depth(depth_frame, contour, color_frame):
    if depth_frame is None or contour is None:
        return None
    
    # Get the bounding box of the plate from the color frame
    x, y, w, h = cv2.boundingRect(contour)
    
    # Crop the depth frame to the plate's area
    depth_roi = depth_frame[y:y+h, x:x+w]
    
    # Calculate the average depth of the plate
    depth_in_mm = np.mean(depth_roi)
    
    # Check for a valid depth reading
    if np.isnan(depth_in_mm) or depth_in_mm == 0:
        return None
    
    # Get the bounding box of the plate from the color frame
    box = cv2.minAreaRect(contour)
    box = cv2.boxPoints(box)
    box = np.array(box, dtype="int")
    
    (tl, tr, br, bl) = perspective.order_points(box)
    
    # The dimensions in pixels
    dA_pixels = np.sqrt(((tl[0] - tr[0]) ** 2) + ((tl[1] - tr[1]) ** 2))
    dB_pixels = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    
    # Convert pixels to real-world dimensions using depth (rough estimate)
    # This formula needs to be calibrated for a precise setup
    # It gives an estimate based on the camera's field of view
    focal_length = 600 # A rough estimate, should be calibrated
    
    width_mm = (dA_pixels * depth_in_mm) / focal_length
    height_mm = (dB_pixels * depth_in_mm) / focal_length

    return (width_mm, height_mm)

# --- SETUP: CAMERA PIPELINE ---
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

# --- SETUP: TEMPLATE ---
template_full_path = "plate1.png"
template_full = cv2.imread(template_full_path)

if template_full is None:
    print("Error: Could not load template image.")
    exit()

template_full_gray = cv2.cvtColor(template_full, cv2.COLOR_BGR2GRAY)
template_full_gray = cv2.GaussianBlur(template_full_gray, (7, 7), 0)

print("Live inspection started. Press 'q' to quit.")

while True:
    frames = pipeline.wait_for_frames()
    depth_frame = frames.get_depth_frame()
    color_frame = frames.get_color_frame()

    if not depth_frame or not color_frame:
        continue

    depth_image = np.asanyarray(depth_frame.get_data())
    color_image = np.asanyarray(color_frame.get_data())
    
    # Preprocessing the live color frame
    frame_gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.GaussianBlur(frame_gray, (7, 7), 0)
    
    # Find contours in the live frame
    edged = cv2.Canny(frame_gray, 50, 100)
    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    
    output_text = "Waiting for plate..."
    result_color = (0, 0, 255)
    
    if cnts and cv2.contourArea(cnts[0]) > 5000:
        main_contour = cnts[0]
        
        # --- DIMENSIONAL CHECK USING DEPTH ---
        live_dims = get_dimensions_from_depth(depth_image, main_contour, color_image)
        if live_dims:
            dim_diff_width = abs(KNOWN_PLATE_WIDTH - live_dims[0])
            dim_diff_height = abs(KNOWN_PLATE_HEIGHT - live_dims[1])
            is_dim_defective = dim_diff_width > TOLERANCE_MM or dim_diff_height > TOLERANCE_MM
        else:
            is_dim_defective = True # Consider a failed depth read a defect for now
        
        # --- SURFACE DEFECT CHECK ---
        # This part requires a reliable alignment, which is more complex with depth data.
        # For a simple setup, we'll assume the plate is centered and in a fixed position.
        
        # Final decision
        if is_dim_defective:
            output_text = "DEFECT DETECTED!"
            result_color = (0, 0, 255)
        else:
            output_text = "Plate is OK."
            result_color = (0, 255, 0)
            
        x, y, w, h = cv2.boundingRect(main_contour)
        cv2.rectangle(color_image, (x, y), (x+w, y+h), result_color, 2)
        cv2.putText(color_image, f"Measured: {live_dims[0]:.1f}x{live_dims[1]:.1f}mm", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Live Inspection", color_image)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

pipeline.stop()
cv2.destroyAllWindows()