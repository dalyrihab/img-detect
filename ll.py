import cv2 
from ultralytics import  YOLO 
model =YOLO("yolo11n.pt")
cap=cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("webcame inaccecible")
while True:
    ret,frame=cap.read()
    if not ret:
        break
    result=model(frame,conf=0.5,verbose=False)[0]
    annotated=result.plot()
    cv2.imshow("YOLO-Webcam",annotated)
    if cv2.waitKey(1)& 0xFF==ord("q"):
        break
cap.release()
cv2.destroyAllWindows()

