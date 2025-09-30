import cv2
import numpy as np
from tensorflow.keras.models import load_model

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
emotion_model = load_model('emotion_model.h5')

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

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
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

    # Draw rects around faces
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype("float")/255.0
        roi_gray = np.expand_dims(roi_gray, axis=1)    # Add Channel
        roi_gray = np.expand_dims(roi_gray, axis=0)    # Add Batch

        # Predict Emotion
        prediction = emotion_model.predict(roi_gray)
        max_index = int(np.argmax(prediction))
        emotion = emotion_labels[max_index]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0),2)  
        cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Display resulting frame
    cv2.imshow('Face and Emotion Detection - Press q to quit', frame)

    # Break loop when q is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
# Release the capture and close all windows
cap.release()
cv2.destroyAllWindows()
