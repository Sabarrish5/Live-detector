import cv2
import numpy as np
from scipy.spatial import distance as dist

# Function to find the midpoint of a line segment
def midpoint(ptA, ptB):
    return ((ptA[0] + ptB[0]) * 0.5, (ptA[1] + ptB[1]) * 0.5)

# Known width of the reference object in real-world units (e.g., cm)
KNOWN_WIDTH = 8.56 

# Function to get the pixel-to-metric ratio
def get_pixel_per_metric(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(gray, 50, 100)
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        c = sorted(contours, key=cv2.contourArea, reverse=True)[0]
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        box = np.array(box, dtype="int")
        (tl, tr, br, bl) = box
        tlbr = dist.euclidean(tl, br)
        trbl = dist.euclidean(tr, bl)
        d_width_pixels = max(tlbr, trbl)
        return d_width_pixels / KNOWN_WIDTH
    return None

# Path to an image of the reference object
pixels_per_metric = get_pixel_per_metric("plate1.png")
print(f"Pixels per metric: {pixels_per_metric}")

if pixels_per_metric is None:
    print("Could not find the reference object in the image. Exiting.")
    exit()

# Start video capture
cap = cv2.VideoCapture(2)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame from camera.")
        break

    # Convert the frame to grayscale and apply Gaussian blur
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(gray, 50, 100)
    
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for c in contours:
        if cv2.contourArea(c) < 1000:
            continue

        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        box = np.array(box, dtype="int")
        
        # Corrected line: replace np.int0 with np.intp
        box = np.intp(box)
        cv2.drawContours(frame, [box], -1, (0, 255, 0), 2)

        (tl, tr, br, bl) = box
        
        (tltrX, tltrY) = midpoint(tl, tr)
        (blbrX, blbrY) = midpoint(bl, br)
        (tlblX, tlblY) = midpoint(tl, bl)
        (trbrX, trbrY) = midpoint(tr, br)
        
        cv2.circle(frame, (int(tltrX), int(tltrY)), 5, (255, 0, 0), -1)
        cv2.circle(frame, (int(blbrX), int(blbrY)), 5, (255, 0, 0), -1)
        cv2.circle(frame, (int(tlblX), int(tlblY)), 5, (255, 0, 0), -1)
        cv2.circle(frame, (int(trbrX), int(trbrY)), 5, (255, 0, 0), -1)

        cv2.line(frame, (int(tltrX), int(tltrY)), (int(blbrX), int(blbrY)), (255, 0, 255), 2)
        cv2.line(frame, (int(tlblX), int(tlblY)), (int(trbrX), int(trbrY)), (255, 0, 255), 2)
        
        d_width_pixels = dist.euclidean((tltrX, tltrY), (blbrX, blbrY))
        d_height_pixels = dist.euclidean((tlblX, tlblY), (trbrX, trbrY))
        
        width = d_width_pixels / pixels_per_metric
        height = d_height_pixels / pixels_per_metric
        
        cv2.putText(frame, "{:.2f}cm".format(width), (int(tltrX - 15), int(tltrY - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, "{:.2f}cm".format(height), (int(trbrX + 10), int(trbrY)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow("Live Dimension Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()