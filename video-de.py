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

count=0
for box in result.boxes:
    cls=int(box.cls.item())
    if result.names[cls]=="person":
        count+=1


    annotated=result.plot()
    cv2.putText(annotated,f"Personnes:{count}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.imshow("YOLO-Webcam",annotated)
    if cv2.waitKey(1)& 0xFF==ord("q"):
            break
cap.release()
cv2.destroyAllWindows()

