from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow import keras
from keras.models import load_model
from keras.utils import load_img, img_to_array
import numpy as np
import os

app = Flask(__name__)

model = load_model('facial_emotion_detection_model.keras')  

# Step 2: Define emotion labels

class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Step 3: Setup upload folder

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Step 4: Emotion detection function

def detect_emotion(img_path):
    img = load_img(img_path, target_size=(48, 48), color_mode='grayscale')
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]
    confidence = round(prediction[0][predicted_index] * 100, 2)

    return predicted_class, confidence

# Step 5: Flask routes

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            return 'No file uploaded!'

       
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

      
        emotion, confidence = detect_emotion(file_path)

        return render_template('index.html',
                               image_path=file_path,
                               emotion=emotion,
                               confidence=confidence)

    return render_template('index.html')
# Step 6: Run Flask app
if __name__ == '__main__':
    app.run(debug=True)
