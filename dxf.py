import cv2
import numpy as np
import imutils
from imutils import perspective
from imutils import contours

# --- CONFIGURATION ---
# The physical size of your reference object in millimeters (e.g., a square on the template)
KNOWN_WIDTH = 50.0

# --- HELPER FUNCTIONS ---
def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)

def get_dimensions(image_path, known_width):
    """
    Measures the dimensions of the objects in an image and calculates pixels per metric.
    Assumes the first found contour is the plate and the second largest is the reference.
    """
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    edged = cv2.Canny(gray, 50, 100)
    edged = cv2.dilate(edged, None, iterations=1)
    edged = cv2.erode(edged, None, iterations=1)

    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    
    (cnts, _) = contours.sort_contours(cnts)

    pixelsPerMetric = None
    plate_dims = None

    for i, c in enumerate(cnts):
        if cv2.contourArea(c) < 100:
            continue

        box = cv2.minAreaRect(c)
        box = cv2.boxPoints(box)
        box = np.array(box, dtype="int")
        box = perspective.order_points(box)

        (tl, tr, br, bl) = box
        (tltrX, tltrY) = midpoint(tl, tr)
        (blbrX, blbrY) = midpoint(bl, br)
        (tlblX, tlblY) = midpoint(tl, bl)
        (trbrX, trbrY) = midpoint(tr, br)
        
        dA = np.sqrt(((tltrX - blbrX) ** 2) + ((tltrY - blbrY) ** 2))
        dB = np.sqrt(((tlblX - trbrX) ** 2) + ((tlblY - trbrY) ** 2))

        if pixelsPerMetric is None and i == 0:
            pixelsPerMetric = dB / known_width
        
        if pixelsPerMetric is not None:
            dimA = dA / pixelsPerMetric
            dimB = dB / pixelsPerMetric
            
            if i == 0:
                plate_dims = (dimA, dimB)

    return plate_dims, pixelsPerMetric, image

# --- MAIN SCRIPT ---
# The path to your perfect plate template image
template_path = "plate1.png"

# Get dimensions of the template plate
template_dims, pixelsPerMetric, template_image = get_dimensions(template_path, KNOWN_WIDTH)
if pixelsPerMetric is None or template_dims is None:
    print("Error: Could not measure template dimensions. Check your image.")
    exit()

# Display the result
output_text = f"Dimensions: {template_dims[0]:.1f} x {template_dims[1]:.1f} mm"
result_color = (0, 255, 0) # Green color

cv2.putText(template_image, output_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, result_color, 2, cv2.LINE_AA)

cv2.imshow("Template Dimensions", template_image)
cv2.waitKey(0)
cv2.destroyAllWindows()