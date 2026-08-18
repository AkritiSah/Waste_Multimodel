import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# Path setup
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))       # .../Waste_Multimodel/model
PROJECT_ROOT = os.path.dirname(BASE_DIR)                    # .../Waste_Multimodel

TRAIN_DIR = os.path.join(PROJECT_ROOT, "dataset", "train")
TEST_DIR = os.path.join(PROJECT_ROOT, "dataset", "test")
CATEGORIES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMG_SIZE = 128

# ---------------------------------------------------------
# Helper to load images from a folder structured as <root>/<category>/*.jpg
# ---------------------------------------------------------
def load_data(root_dir):
    data = []
    labels = []
    for idx, category in enumerate(CATEGORIES):
        folder = os.path.join(root_dir, category)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Folder not found: {folder}")

        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue  # skip unreadable/corrupt files
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0
            data.append(img)
            labels.append(idx)

    data = np.array(data, dtype="float32")
    labels = to_categorical(np.array(labels), num_classes=len(CATEGORIES))
    return data, labels

# ---------------------------------------------------------
# Step 3 — Load train and test data separately
# ---------------------------------------------------------
print("Loading training data...")
X_train, y_train = load_data(TRAIN_DIR)
print("Loading test data...")
X_test, y_test = load_data(TEST_DIR)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

# ---------------------------------------------------------
# Step 4 — Build the CNN model
# ---------------------------------------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(CATEGORIES), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ---------------------------------------------------------
# Step 5 — Train the model
# ---------------------------------------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=32
)

model_save_path = os.path.join(BASE_DIR, "waste_classifier_model.h5")
model.save(model_save_path)
print("Model saved successfully at:", model_save_path)

# ---------------------------------------------------------
# Step 6 — Plot training results
# ---------------------------------------------------------
plt.plot(history.history['accuracy'], label='train_accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig(os.path.join(BASE_DIR, "training_accuracy.png"))
plt.show()