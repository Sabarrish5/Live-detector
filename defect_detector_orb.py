import cv2
import numpy as np
import imutils

# --- SETUP ---
# The path to your perfect plate template image and the image to inspect
template_path = "metal_plate.jpg"
live_path = "metal_plate.jpg"

template_img = cv2.imread(template_path)
live_img = cv2.imread(live_path)

if template_img is None or live_img is None:
    print("Error: Could not load images. Please check filenames.")
    exit()

# 1. Preprocessing: Convert to grayscale
template_gray = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY)
live_gray = cv2.cvtColor(live_img, cv2.COLOR_BGR2GRAY)

# 2. Use ORB to find keypoints and descriptors
orb = cv2.ORB_create(nfeatures=1000) # nfeatures can be adjusted for more points
kp1, des1 = orb.detectAndCompute(template_gray, None)
kp2, des2 = orb.detectAndCompute(live_gray, None)

# 3. Match the features using a Brute-Force Matcher
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)

# Sort the matches by their distance to find the best ones
matches = sorted(matches, key=lambda x: x.distance)

# Keep only the top 10% of matches as a good starting point
num_good_matches = int(len(matches) * 0.10)
matches = matches[:num_good_matches]

# 4. Find the homography (transformation matrix) to align the images
src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

# 5. Warp the live image to align it with the template
h, w = template_gray.shape
aligned_live = cv2.warpPerspective(live_gray, M, (w, h))

# 6. Image Subtraction to find differences
difference = cv2.absdiff(template_gray, aligned_live)

# 7. Threshold the difference image to highlight defects
_, thresholded_diff = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)

# 8. Count the number of defective pixels
defect_pixels = np.count_nonzero(thresholded_diff)
TOLERANCE_THRESHOLD = 500 # Adjust this value

# 9. Make a decision and display the results
output_text = f"Defective Pixels: {defect_pixels}"
if defect_pixels > TOLERANCE_THRESHOLD:
    output_text += " -> DEFECT DETECTED!"
    result_color = (0, 0, 255) # Red
else:
    output_text += " -> Plate is OK."
    result_color = (0, 255, 0) # Green

# Draw the final images
aligned_live_color = cv2.warpPerspective(live_img, M, (w, h))
display_images = np.hstack([template_img, aligned_live_color])
display_images = cv2.resize(display_images, (int(display_images.shape[1] * 0.5), int(display_images.shape[0] * 0.5)))
cv2.putText(display_images, output_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, result_color, 2, cv2.LINE_AA)

cv2.imshow("Difference Image", thresholded_diff)
cv2.imshow("Inspection Result", display_images)
cv2.waitKey(0)
cv2.destroyAllWindows()