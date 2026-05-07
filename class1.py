from keras.models import load_model
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load trained model
model = load_model("HorsesOrHumans.keras")

IMAGE_SIZE = (150, 150)
classes = ["Horse", "Human"]

def preprocess_image(path):
    img = cv2.imread(path)

    if img is None:
        print("Error: Image not found")
        return None

    img = cv2.resize(img, IMAGE_SIZE)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# CHANGE THIS to your image
image_path = "brownhorse.png"

# Preprocess
processed = preprocess_image(image_path)

if processed is not None:
    prediction = model.predict(processed)

    label = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    print("\nPrediction:", classes[label])
    print("Confidence:", f"{confidence:.2f}%")

    # Show image
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(img)
    plt.title(f"{classes[label]} ({confidence:.2f}%)")
    plt.axis("off")
    plt.show()