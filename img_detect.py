import cv2

# Load the pre-trained Haar Cascasde Classifier for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Start video capture from default webcam (0)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Couldn't open camera")
    exit()

while True:
    # Capture frame by frame
    ret, frame = cap.read()

    # If frame is read correctly, ret will be true
    if not ret:
        print("Error: Failed to capture image.")
        break

    # Face Detection works better on GRAYSCALE
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # Draw rects around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)    # Blue rectangle with thickness 2

    # Display resulting frame
    cv2.imshow('Face Detection - Press q to quit', frame)

    # Break loop when q is pressed 
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
# Release the capture and close all windows
cap.release()
cv2.destroyAllWindows()