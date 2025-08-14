import cv2
import numpy as np
import imutils
from imutils import perspective, contours

# --- CONFIGURATION ---
KNOWN_PLATE_WIDTH = 50.0  # The width of the plate from the DXF file

# --- HELPER FUNCTIONS ---
def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)

# --- MAIN SCRIPT ---
image_path = "plate1.png"
image = cv2.imread(image_path)
if image is None:
    print(f"Error: Could not load image from {image_path}")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (7, 7), 0)

edged = cv2.Canny(gray, 50, 100)
edged = cv2.dilate(edged, None, iterations=1)
edged = cv2.erode(edged, None, iterations=1)

cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnts = imutils.grab_contours(cnts)
cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

pixelsPerMetric = None
output_image = image.copy()
circle_count = 4

print("--- Measuring Dimensions ---")

if cnts:
    main_plate_contour = cnts[0]
    box = cv2.minAreaRect(main_plate_contour)
    box = cv2.boxPoints(box)
    box = np.array(box, dtype="int")
    (tl, tr, br, bl) = perspective.order_points(box)
    
    dA = np.sqrt(((tl[0] - tr[0]) ** 2) + ((tl[1] - tr[1]) ** 2))
    dB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    pixelsPerMetric = dA / KNOWN_PLATE_WIDTH
    
    dimA_mm = dA / pixelsPerMetric
    dimB_mm = dB / pixelsPerMetric
    
    print(f"Plate Dimensions: {dimA_mm:.2f}mm x {dimB_mm:.2f}mm")
    
for c in cnts[1:]:
    if cv2.contourArea(c) < 50:
        continue

    if pixelsPerMetric is not None:
        (x, y), radius = cv2.minEnclosingCircle(c)
        radius_mm = radius / pixelsPerMetric
        
        circle_count += 1
        
        cv2.circle(output_image, (int(x), int(y)), int(radius), (0, 0, 255), 2)
        cv2.putText(output_image, f"R: {radius_mm:.1f}mm", (int(x) + 20, int(y) - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        cv2.putText(output_image, f"D: {radius_mm*2:.1f}mm", (int(x) + 20, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        
        print(f"  - Circle {circle_count}: Radius = {radius_mm:.2f}mm, Diameter = {radius_mm*2:.2f}mm")

print(f"Total circles found: {circle_count}")

output_image = cv2.resize(output_image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

cv2.imshow("Template Dimensions", output_image)
cv2.waitKey(0)
cv2.destroyAllWindows()