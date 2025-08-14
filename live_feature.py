import cv2
import numpy as np

# --- CONFIGURATION ---
CAMERA_INDEX = 2 # The index of your external camera
TOLERANCE_THRESHOLD = 500  # for surface defects

# --- SETUP ---
template_path = "plate1.png"
template_img = cv2.imread(template_path)

if template_img is None:
    print("Error: Could not load template image.")
    exit()

template_gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
template_gray = cv2.GaussianBlur(template_gray, (7, 7), 0)

th, tw = template_gray.shape

# --- LIVE VIDEO PROCESSING ---
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Error: Could not open video stream. Check camera index.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Live inspection started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.GaussianBlur(frame_gray, (7, 7), 0)
    
    # We will resize the live frame to match the template size for a direct comparison
    live_resized_gray = cv2.resize(frame_gray, (tw, th))
    
    # Image Subtraction to find differences
    difference = cv2.absdiff(template_gray, live_resized_gray)
    
    # Threshold the difference image to highlight defects
    _, thresholded_diff = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)
    
    # Count the number of defective pixels
    defect_pixels = np.count_nonzero(thresholded_diff)
    
    # Make a decision
    is_defective = defect_pixels > TOLERANCE_THRESHOLD
    output_text = f"Defective Pixels: {defect_pixels}"
    
    if is_defective:
        output_text += " -> DEFECT DETECTED!"
        result_color = (0, 0, 255)
    else:
        output_text += " -> Plate is OK."
        result_color = (0, 255, 0)
        
    cv2.putText(frame, output_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, result_color, 2)
    
    cv2.imshow("Difference Image", thresholded_diff)
    cv2.imshow("Live Inspection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()