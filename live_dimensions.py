import cv2
import numpy as np
import imutils
from imutils import perspective, contours

# --- CONFIGURATION ---
KNOWN_PLATE_WIDTH = 50.0  # The width of the plate from the DXF file
CAMERA_INDEX = 2  # The index of your external camera
DIMENSIONAL_TOLERANCE = 1.0 # for dimensional defects in mm

# --- HELPER FUNCTION FOR DIMENSIONS ---
def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)

def get_plate_dimensions(image_data, pixels_per_metric):
    """
    Measures the dimensions of the plate in a given frame.
    """
    if image_data is None:
        return None
        
    gray = cv2.cvtColor(image_data, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    edged = cv2.Canny(gray, 50, 100)
    edged = cv2.dilate(edged, None, iterations=1)
    edged = cv2.erode(edged, None, iterations=1)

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
    
    dA = np.sqrt(((tl[0] - tr[0]) ** 2) + ((tl[1] - tr[1]) ** 2))
    dB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    
    dimA_mm = dA / pixels_per_metric
    dimB_mm = dB / pixels_per_metric
    
    return (dimA_mm, dimB_mm)

# --- SETUP: INITIAL CALIBRATION ---
template_path = "plate1.png"
template_img = cv2.imread(template_path)
if template_img is None:
    print("Error: Could not load template image.")
    exit()

# Get the initial pixel dimensions of the plate to calculate the ratio
template_gray_for_cal = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
template_gray_for_cal = cv2.GaussianBlur(template_gray_for_cal, (7, 7), 0)
edged_for_cal = cv2.Canny(template_gray_for_cal, 50, 100)
cnts_for_cal = cv2.findContours(edged_for_cal.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts_for_cal = imutils.grab_contours(cnts_for_cal)
cnts_for_cal = sorted(cnts_for_cal, key=cv2.contourArea, reverse=True)

if not cnts_for_cal:
    print("Error: Could not find plate contour in the template for calibration.")
    exit()

main_template_contour = cnts_for_cal[0]
box_template = cv2.minAreaRect(main_template_contour)
box_points_template = cv2.boxPoints(box_template)
(tl, tr, br, bl) = perspective.order_points(box_points_template)
dA_template = np.sqrt(((tl[0] - tr[0]) ** 2) + ((tl[1] - tr[1]) ** 2))

pixelsPerMetric = dA_template / KNOWN_PLATE_WIDTH
template_dims = (KNOWN_PLATE_WIDTH, (np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))) / pixelsPerMetric)

if pixelsPerMetric is None or template_dims is None:
    print("Error: Could not measure template dimensions. Check plate1.png.")
    exit()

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

    live_plate_dims = get_plate_dimensions(frame, pixelsPerMetric)
    
    if live_plate_dims:
        dim_diff_width = abs(template_dims[0] - live_plate_dims[0])
        dim_diff_height = abs(template_dims[1] - live_plate_dims[1])
        is_dim_defective = dim_diff_width > DIMENSIONAL_TOLERANCE or dim_diff_height > DIMENSIONAL_TOLERANCE
        
        if is_dim_defective:
            output_text = "DEFECT DETECTED!"
            result_color = (0, 0, 255)
        else:
            output_text = "Plate is OK."
            result_color = (0, 255, 0)
        
        cv2.putText(frame, f"Template Dims: {template_dims[0]:.1f}x{template_dims[1]:.1f}mm", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Live Dims: {live_plate_dims[0]:.1f}x{live_plate_dims[1]:.1f}mm", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, output_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, result_color, 2)
    else:
        cv2.putText(frame, "Waiting for plate...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
    cv2.imshow("Live Inspection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()