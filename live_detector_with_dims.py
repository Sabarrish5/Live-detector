import cv2
import numpy as np
import imutils
from imutils import perspective, contours

# --- CONFIGURATION ---
# The physical dimensions of your template plate in millimeters
KNOWN_TEMPLATE_WIDTH_MM = 50  # <--- SET THIS TO THE REAL WIDTH OF YOUR PLATE
# The pixel width of your template plate
KNOWN_TEMPLATE_WIDTH_PIXELS = 50 # <--- SET THIS TO THE PIXEL WIDTH OF YOUR PLATE
# The index of your external camera
CAMERA_INDEX = 2

# --- HELPER FUNCTIONS ---
def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)

def get_dimensions_from_frame(image_data, pixels_per_metric):
    if image_data is None:
        return None
        
    gray = cv2.cvtColor(image_data, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(gray, 50, 100)
    
    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

    if not cnts:
        return None
        
    main_contour = cnts[0]
    if cv2.contourArea(main_contour) < 100:
        return None

    box = cv2.minAreaRect(main_contour)
    box = cv2.boxPoints(box)
    box = np.array(box, dtype="int")
    (tl, tr, br, bl) = perspective.order_points(box)
    
    dA = np.sqrt(((tl[0] - tr[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    dB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    
    dimA_mm = dA / pixels_per_metric
    dimB_mm = dB / pixels_per_metric
    
    return (dimA_mm, dimB_mm)

# --- SETUP ---
template_full_path = "template_full.png"
template_part_path = "template_parts.png"

template_full = cv2.imread(template_full_path)
template_part = cv2.imread(template_part_path)

if template_full is None or template_part is None:
    print("Error: Could not load template images.")
    print("Make sure 'template.jpg' and 'template_part.jpg' are in the same folder.")
    exit()

# --- MANUAL CALIBRATION HERE ---
pixelsPerMetric = KNOWN_TEMPLATE_WIDTH_PIXELS / KNOWN_TEMPLATE_WIDTH_MM
template_dims = (KNOWN_TEMPLATE_WIDTH_MM, template_full.shape[0] / pixelsPerMetric)

template_full_gray = cv2.cvtColor(template_full, cv2.COLOR_BGR2GRAY)
template_part_gray = cv2.cvtColor(template_part, cv2.COLOR_BGR2GRAY)
template_full_gray = cv2.GaussianBlur(template_full_gray, (7, 7), 0)
template_part_gray = cv2.GaussianBlur(template_part_gray, (7, 7), 0)

th_full, tw_full = template_full_gray.shape
th_part, tw_part = template_part_gray.shape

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
    
    result = cv2.matchTemplate(frame_gray, template_part_gray, cv2.TM_CCOEFF_NORMED)
    (_, maxVal, _, maxLoc) = cv2.minMaxLoc(result)
    
    output_text = "Waiting for plate..."
    result_color = (0, 0, 255)
    
    if maxVal > 0.6: # Confidence score
        topLeft = (maxLoc[0], maxLoc[1])
        bottomRight = (topLeft[0] + tw_part, topLeft[1] + th_part)
        
        topLeft_full = (topLeft[0], topLeft[1])
        bottomRight_full = (topLeft[0] + tw_full, topLeft[1] + th_full)
        
        if (topLeft_full[0] >= 0 and topLeft_full[1] >= 0 and
            bottomRight_full[0] <= frame.shape[1] and 
            bottomRight_full[1] <= frame.shape[0]):
            
            aligned_frame_gray = frame_gray[topLeft_full[1]:bottomRight_full[1], topLeft_full[0]:bottomRight_full[0]]
            aligned_frame_color = frame[topLeft_full[1]:bottomRight_full[1], topLeft_full[0]:bottomRight_full[0]]
            
            live_plate_dims = get_dimensions_from_frame(aligned_frame_color, pixelsPerMetric)

            dim_diff_width = abs(template_dims[0] - live_plate_dims[0])
            dim_diff_height = abs(template_dims[1] - live_plate_dims[1])
            is_dim_defective = dim_diff_width > 1.0 or dim_diff_height > 1.0

            difference = cv2.absdiff(template_full_gray, aligned_frame_gray)
            _, thresholded_diff = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)
            defect_pixels = np.count_nonzero(thresholded_diff)
            is_surface_defective = defect_pixels > 500

            if is_surface_defective or is_dim_defective:
                output_text = "DEFECT DETECTED!"
                result_color = (0, 0, 255)
            else:
                output_text = "Plate is OK."
                result_color = (0, 255, 0)
            
            cv2.rectangle(frame, topLeft_full, bottomRight_full, result_color, 2)
            cv2.putText(frame, f"Template: {template_dims[0]:.1f}x{template_dims[1]:.1f}mm", (topLeft_full[0], topLeft_full[1] - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, f"Live: {live_plate_dims[0]:.1f}x{live_plate_dims[1]:.1f}mm", (topLeft_full[0], topLeft_full[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, output_text, (topLeft_full[0], topLeft_full[1] + th_full + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, result_color, 2)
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