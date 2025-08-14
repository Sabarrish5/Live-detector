import cv2
import numpy as np
import ezdxf
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.addons.drawing import Frontend, RenderContext
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
import tkinter as tk
from tkinter import filedialog
import sys

class DXFOverlay:
    def __init__(self):
        self.cap = cv2.VideoCapture(2) # Camera index 0 for default
        if not self.cap.isOpened():
            print("Error: Cannot open webcam.")
            sys.exit()
        
        self.dxf_image = None
        self.dxf_template_gray = None
        self.scale = 1.0
        self.color = (0, 255, 0)    
        self.position = (0, 0)
        self.dxf_path = None
        
        cv2.namedWindow('Live DXF Overlay', cv2.WINDOW_NORMAL)
        self.create_trackbars()
        
        # Comparison parameters
        self.TOLERANCE_THRESHOLD = 500  # For surface defects
        self.ORB_FEATURES = 1000

    def create_trackbars(self):
        cv2.createTrackbar('Scale', 'Live DXF Overlay', 100, 200, lambda x: None)
        cv2.createTrackbar('X Position', 'Live DXF Overlay', 0, 1000, lambda x: None)
        cv2.createTrackbar('Y Position', 'Live DXF Overlay', 0, 1000, lambda x: None)

    def browse_dxf_file(self):
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Select DXF File",
            filetypes=[("DXF Files", "*.dxf"), ("All Files", "*.*")]
        )
        return file_path

    def render_dxf(self, dxf_path):
        try:
            doc = ezdxf.readfile(dxf_path)
            modelspace = doc.modelspace()
            
            fig = plt.figure(facecolor='none', edgecolor='none')
            ax = fig.add_axes([0, 0, 1, 1], frame_on=False)
            ax.set_axis_off()
            
            context = RenderContext(doc)
            backend = MatplotlibBackend(ax)
            Frontend(context, backend).draw_layout(doc.modelspace(), finalize=True)
            
            buf = BytesIO()
            plt.savefig(buf, format='png', transparent=True, dpi=100, bbox_inches='tight', pad_inches=0)
            plt.close(fig)
            buf.seek(0)
            
            pil_img = Image.open(buf)
            img = np.array(pil_img)
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
            
            mask = img[:, :, 3] > 0
            for c in range(3):
                img[:, :, c] = np.where(mask, self.color[c], img[:, :, c])
                
            return img
            
        except Exception as e:
            print(f"Error rendering DXF: {e}")
            return None

    def compare_dxf_to_image(self, template_img_gray, live_img_color):
        """
        Compares a captured live image to the rendered DXF template.
        Returns a status string and the defect pixel count.
        """
        try:
            live_gray = cv2.cvtColor(live_img_color, cv2.COLOR_BGR2GRAY)
            
            orb = cv2.ORB_create(nfeatures=self.ORB_FEATURES)
            kp1, des1 = orb.detectAndCompute(template_img_gray, None)
            kp2, des2 = orb.detectAndCompute(live_gray, None)
            
            if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
                return "Error: Not enough features to compare.", 0
            
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)
            
            if len(matches) < 10:
                return "Error: Not enough good matches.", 0

            src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

            h, w = template_img_gray.shape
            aligned_live = cv2.warpPerspective(live_gray, M, (w, h))
            
            difference = cv2.absdiff(template_img_gray, aligned_live)
            _, thresholded_diff = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)
            defect_pixels = np.count_nonzero(thresholded_diff)
            
            if defect_pixels > self.TOLERANCE_THRESHOLD:
                return "NOT OK", defect_pixels
            else:
                return "OK", defect_pixels

        except Exception as e:
            return f"Error in comparison: {e}", 0

    def update_overlay(self):
        self.scale = cv2.getTrackbarPos('Scale', 'Live DXF Overlay') / 100.0
        self.position = (
            cv2.getTrackbarPos('X Position', 'Live DXF Overlay'),
            cv2.getTrackbarPos('Y Position', 'Live DXF Overlay')
        )

    def run(self):
        self.dxf_path = self.browse_dxf_file()
        if not self.dxf_path:
            print("No file selected.")
            return

        self.dxf_image = self.render_dxf(self.dxf_path)
        if self.dxf_image is None:
            print("Failed to render DXF file.")
            return
        
        self.dxf_template_gray = cv2.cvtColor(self.dxf_image, cv2.COLOR_BGR2GRAY)
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame_with_overlay = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
            self.update_overlay()
            
            # --- OVERLAY LOGIC ---
            if self.dxf_image is not None:
                h, w = self.dxf_image.shape[:2]
                scaled_img = cv2.resize(
                    self.dxf_image,
                    (int(w * self.scale), int(h * self.scale)),
                    interpolation=cv2.INTER_AREA
                )
                x, y = self.position
                frame_h, frame_w = frame_with_overlay.shape[:2]
                overlay_h, overlay_w = scaled_img.shape[:2]
                y1, y2 = max(0, y), min(frame_h, y + overlay_h)
                x1, x2 = max(0, x), min(frame_w, x + overlay_w)
                src_y1 = max(0, -y)
                src_x1 = max(0, -x)
                src_y2 = src_y1 + (y2 - y1)
                src_x2 = src_x1 + (x2 - x1)
                
                if src_y2 > src_y1 and src_x2 > src_x1:
                    alpha = scaled_img[src_y1:src_y2, src_x1:src_x2, 3] / 255.0
                    for c in range(3):
                        frame_with_overlay[y1:y2, x1:x2, c] = (
                            alpha * scaled_img[src_y1:src_y2, src_x1:src_x2, c] +
                            (1 - alpha) * frame_with_overlay[y1:y2, x1:x2, c]
                        )
            
            cv2.putText(frame_with_overlay, "Press SPACE to Capture", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow('Live DXF Overlay', cv2.cvtColor(frame_with_overlay, cv2.COLOR_BGRA2BGR))
            
            key = cv2.waitKey(1)
            if key == ord(' '):
                print("Capturing image for comparison...")
                result_status, defect_pixels = self.compare_dxf_to_image(self.dxf_template_gray, frame)
                
                result_color = (0, 255, 0) if result_status == "OK" else (0, 0, 255)
                
                # Display the result in a new window
                result_image = frame.copy()
                cv2.putText(result_image, f"Status: {result_status}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, result_color, 2)
                cv2.putText(result_image, f"Defects: {defect_pixels} pixels", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, result_color, 2)
                cv2.imshow('Inspection Result', result_image)
            
            if key == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    overlay = DXFOverlay()
    overlay.run()