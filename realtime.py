import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os


model_path = "resnet_emotion_model.h5"

if not os.path.exists(model_path):
    print("Model file not found!")
    print("Download it from README and place in this folder.")
    exit()

model = load_model(model_path)

class_labels = ['Angry', 'Disgust', 'Fear', 'Happy','Neutral' ,'Sad', 'Surprise']


face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    from collections import deque
    emotion_buffer = deque(maxlen=10)
    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]

        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        face = cv2.equalizeHist(face)
        face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB)
        
        face = cv2.resize(face, (224, 224))
        face = face / 255.0
        face = np.reshape(face, (1, 224, 224, 3))

        
        preds = model.predict(face, verbose=0)
        confidence = np.max(preds)
        emotion_buffer.append(class_labels[np.argmax(preds)])
        emotion = max(set(emotion_buffer), key=emotion_buffer.count)

        if confidence < 0.6:
            emotion = "Uncertain"

        
        text = f"{emotion} ({confidence:.2f})"

        cv2.putText(frame, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0), 2)

        cv2.rectangle(frame, (x, y), (x+w, y+h),
                      (255, 0, 0), 2)

    cv2.imshow("Emotion Detection (ResNet50)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()