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
    X, y = [], [] #X stores images data and y stores labels
    classes = {"C": 0, "T": 1} #represnts C as ) and T as 1

    for label, cls_id in classes.items(): #looping through all images in folder
        class_dir = os.path.join(DATA_DIR, label)
        for fname in os.listdir(class_dir): # reading the dir and converting each image into grayscale
            path = os.path.join(class_dir, fname)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) #re-size the image into 64 x 64 px (Consistent input size for the neural network.)
            X.append(img) #storing images 
            y.append(cls_id)#storing lables 

    X = np.array(X, dtype=np.float32) / 255.0
    X = np.expand_dims(X, axis=-1)  # CNN accepts 4 parameter N no. of images and 1 grayscale channel(N, 64, 64, 1)
    y = to_categorical(np.array(y), num_classes=2)

    return X, y

X, y = load_data() #loadin dataset

print("Dataset shape:", X.shape, y.shape)

X_train, X_val, y_train, y_val = train_test_split(    #Spliting the dataset 80% train 20% validation
    X, y, test_size=0.2, random_state=42, shuffle=True
)

model = Sequential([                                                #Building the CNN (Sequential means adding the layer one after another)
    Conv2D(16, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2,2),                           #Pooling extracts features of images

    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),                                                  #Converts into 1D vector
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(2, activation='softmax')
])

model.compile(                                      #compiling model
    optimizer=Adam(1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

history = model.fit(                            #Traning the model epochs=20 (train 20 times over dataset ) 
    X_train, y_train,                           #batch_size=16 (process 16 images at a time)
    epochs=20,
    batch_size=16,
    validation_data=(X_val, y_val)
)

model.save("letter_model3.h5")         #saving model
print("Saved model as letter_model2.h5")