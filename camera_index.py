import cv2

def list_cameras():  
    index = 3  
    while True:
        cap = cv2.VideoCapture(index)
        if not cap.read()[0]:
            print(f"Found {index} cameras.")
            break
        else:
            print(f"Camera found at index: {index}")
            cap.release()
            index += 1

list_cameras()