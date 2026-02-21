import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

DATA_DIR = "letters_prepared"
IMG_SIZE = 64

def load_data():
    X, y = [], []
    classes = {"C": 0, "T": 1}

    for label, cls_id in classes.items():
        class_dir = os.path.join(DATA_DIR, label)
        for fname in os.listdir(class_dir):
            path = os.path.join(class_dir, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X.append(img)
            y.append(cls_id)

    X = np.array(X, dtype=np.float32) / 255.0
    X = np.expand_dims(X, axis=-1)  # (N, 64, 64, 1)
    y = to_categorical(np.array(y), num_classes=2)

    return X, y

X, y = load_data()

print("Dataset shape:", X.shape, y.shape)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

model = Sequential([
    Conv2D(16, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2,2),

    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(2, activation='softmax')
])

model.compile(
    optimizer=Adam(1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=16,
    validation_data=(X_val, y_val)
)

model.save("letter_model.h5")
print("Saved model as letter_model.h5")