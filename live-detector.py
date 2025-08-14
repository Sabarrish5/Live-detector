import cv2
import numpy as np

# --- SETUP ---
# The path to your template images
template_full_path = "metal_plate.jpg"
template_part_path = "metal_plate.jpg"

# --- CAMERA CONFIGURATION ---
# Change this to the index of your external camera (e.g., 1, 2, etc.)
camera_index = 2

# Load the full and partial templates
template_full = cv2.imread(template_full_path)
template_part = cv2.imread(template_part_path)

if template_full is None or template_part is None:
    print("Error: Could not load template images.")
    print("Please make sure 'template_full.jpg' and 'template_part.jpg' are in the same folder.")
    exit()

# Preprocess the templates once
template_full_gray = cv2.cvtColor(template_full, cv2.COLOR_BGR2GRAY)
template_part_gray = cv2.cvtColor(template_part, cv2.COLOR_BGR2GRAY)
template_full_gray = cv2.GaussianBlur(template_full_gray, (7, 7), 0)
template_part_gray = cv2.GaussianBlur(template_part_gray, (7, 7), 0)

# Get the dimensions of the full and partial templates
th_full, tw_full = template_full_gray.shape
th_part, tw_part = template_part_gray.shape

# --- LIVE VIDEO PROCESSING ---
cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Could not open video stream. Please check your camera connection and index.")
    exit()

# --- ADDED LINES TO SET RESOLUTION ---
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
# --- END OF ADDED LINES ---

# Define a tolerance threshold for defect pixels
TOLERANCE_THRESHOLD = 500
MATCH_CONFIDENCE = 0.6

print("Live inspection started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab a frame. Trying again...")
        continue # Continue the loop to try grabbing the next frame

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.GaussianBlur(frame_gray, (7, 7), 0)
    
    result = cv2.matchTemplate(frame_gray, template_part_gray, cv2.TM_CCOEFF_NORMED)
    (_, maxVal, _, maxLoc) = cv2.minMaxLoc(result)
    
    output_text = "Waiting for plate..."
    result_color = (0, 0, 255)
    
    if maxVal > MATCH_CONFIDENCE:
        topLeft = (maxLoc[0], maxLoc[1])
        bottomRight = (topLeft[0] + tw_part, topLeft[1] + th_part)
        
        topLeft_full = (topLeft[0], topLeft[1])
        bottomRight_full = (topLeft[0] + tw_full, topLeft[1] + th_full)
        
        if (bottomRight_full[0] <= frame.shape[1] and 
            bottomRight_full[1] <= frame.shape[0]):
            
            aligned_frame_gray = frame_gray[topLeft_full[1]:bottomRight_full[1], topLeft_full[0]:bottomRight_full[0]]
            
            difference = cv2.absdiff(template_full_gray, aligned_frame_gray)
            _, thresholded_diff = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)
            defect_pixels = np.count_nonzero(thresholded_diff)
            
            is_defective = defect_pixels > TOLERANCE_THRESHOLD
            output_text = f"Defective Pixels: {defect_pixels}"
            
            if is_defective:
                output_text += " -> DEFECT DETECTED!"
                result_color = (0, 0, 255)
            else:
                output_text += " -> Plate is OK."
                result_color = (0, 255, 0)
            
            cv2.rectangle(frame, topLeft_full, bottomRight_full, result_color, 2)
            cv2.putText(frame, output_text, (topLeft_full[0], topLeft_full[1] - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, result_color, 2)
            
            cv2.imshow("Difference Image", thresholded_diff)
        else:
             cv2.putText(frame, "Adjust position: plate out of frame.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
             cv2.imshow("Difference Image", np.zeros_like(template_full_gray))
    
    else:
        cv2.putText(frame, "Waiting for plate...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Difference Image", np.zeros_like(template_full_gray))
        
    cv2.imshow("Live Inspection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()