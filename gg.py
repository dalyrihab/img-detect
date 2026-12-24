import cv2
img=cv2.imread("h1.jpg")
if img is None :
    raise FileNotFoundError("h1.jpg")
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

blur=cv2.GaussianBlur(gray,(5,5),0)
cv2.imshow("Mon image ",gray)
print(img.shape)

# cv2.imshow("Mon image ",img)
edges=cv2.Canny(blur,50,150)
cv2.imwrite("contours.jpg",edges)
cv2.waitKey(0)
cv2.destroyAllWindows()
