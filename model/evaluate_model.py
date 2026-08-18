import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
TEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "test")
CATEGORIES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = 128

# Load test data
X_test, y_test = [], []
for idx, category in enumerate(CATEGORIES):
    folder = os.path.join(TEST_DIR, category)
    for img_name in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, img_name))
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) / 255.0
        X_test.append(img)
        y_test.append(idx)

X_test = np.array(X_test, dtype="float32")
y_test = np.array(y_test)

# Load trained model
model = load_model(os.path.join(BASE_DIR, "waste_classifier_model.h5"))

# Predict
predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

# Report
print(classification_report(y_test, y_pred, target_names=CATEGORIES))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CATEGORIES, yticklabels=CATEGORIES)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig(os.path.join(BASE_DIR, "confusion_matrix.png"))
plt.show()