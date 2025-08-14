import cv2
import numpy as np
from scipy.spatial import distance as dist

# --- CONFIGURATION ---
REFERENCE_IMAGE_PATH = 'plate1.png'
# The actual side length of the plate in the reference image (in cm).
ASSUMED_PLATE_DIMENSION_CM = 5.0
DIMENSION_TOLERANCE_PERCENT = 5  # 5% tolerance for dimensions
CAMERA_INDEX = 2 # Your camera index is set to 2

# --- HELPER FUNCTIONS ---

def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)

def get_reference_data(image_path):
    """
    Analyzes the reference image to extract known dimensions.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Error: Could not read reference image at {image_path}")
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(gray, 50, 100)
    
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise ValueError("No contours found in the reference image.")

    plate_contour = sorted(contours, key=cv2.contourArea, reverse=True)[0]
    rect = cv2.minAreaRect(plate_contour)
    (width_pixels, height_pixels) = rect[1]

    pixels_per_metric = max(width_pixels, height_pixels) / ASSUMED_PLATE_DIMENSION_CM
    
    return {
        'pixels_per_metric': pixels_per_metric,
        'known_width_cm': ASSUMED_PLATE_DIMENSION_CM,
        'known_height_cm': ASSUMED_PLATE_DIMENSION_CM,
    }

# --- MAIN EXECUTION ---
try:
    ref_data = get_reference_data(REFERENCE_IMAGE_PATH)
    print("Reference data extracted successfully:")
    print(f"  - Pixels per cm: {ref_data['pixels_per_metric']:.2f}")
    print(f"  - Known plate dimensions: {ref_data['known_width_cm']} x {ref_data['known_height_cm']} cm")
except (FileNotFoundError, ValueError) as e:
    print(e)
    exit()

cap = cv2.VideoCapture(CAMERA_INDEX)  
if not cap.isOpened():
    print("Error: Could not open video stream. Check camera index or if another program is using the camera.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame.")
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(gray, 50, 100)
    
    # Use RETR_EXTERNAL to find only the outermost contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        plate_contour = sorted(contours, key=cv2.contourArea, reverse=True)[0]
        if cv2.contourArea(plate_contour) > 1000: # Filter out small contours
            rect = cv2.minAreaRect(plate_contour)
            box = cv2.boxPoints(rect)
            box = np.array(box, dtype="int")
            box = np.intp(box)
            
            (tl, tr, br, bl) = box
            d_width_pixels = dist.euclidean(tl, tr)
            d_height_pixels = dist.euclidean(tl, bl)
            
            width_cm = d_width_pixels / ref_data['pixels_per_metric']
            height_cm = d_height_pixels / ref_data['pixels_per_metric']
            
            # --- VERIFICATION LOGIC ---
            is_correct_dimensions = (
                abs(width_cm - ref_data['known_width_cm']) / ref_data['known_width_cm'] < (DIMENSION_TOLERANCE_PERCENT / 100) and
                abs(height_cm - ref_data['known_height_cm']) / ref_data['known_height_cm'] < (DIMENSION_TOLERANCE_PERCENT / 100)
            )
            
            if is_correct_dimensions:
                color = (0, 255, 0)
                status = "Status: Correct"
            else:
                color = (0, 0, 255)
                status = "Status: Incorrect Dimensions"
            
            cv2.drawContours(frame, [box], -1, color, 2)
            cv2.putText(frame, status, (box[0][0], box[0][1] - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            cv2.putText(frame, f"W: {width_cm:.2f}cm", (int(tl[0]), int(tl[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, f"H: {height_cm:.2f}cm", (int(bl[0] - 80), int(bl[1])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow("Plate Verification", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()