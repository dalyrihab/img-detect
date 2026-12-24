from ultralytics import YOLO
model=YOLO("yolo11n.pt")
results=model.predict(source="h1.jpg",conf=0.25,iou=.50)
# results[0].show()
# results[0].save(filename="resultat.jpg")
for box in results[0].boxes:
    cls=int(box.cls.item())
    name = results[0].names[cls]
    score=float(box.conf.item())
    coords=box.xyxy[0].tolist()
    print("Object:",name)
    print("Confiance:",round(score,2))
    print("Coordonnees",coords)
    print("----------------")