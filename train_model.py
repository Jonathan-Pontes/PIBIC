import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

DATASET_DIR = r'C:\Users\jonat\Downloads\Pesquisa\arquivos_captcha\dataset'
IMG_SIZE = 28

ALPHABET = sorted([
    '2', '3', '4', '6', '7', '8', '9',
    'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
    'J', 'K', 'L', 'N', 'P', 'Q', 'R', 'T',
    'U', 'V', 'X', 'Y', 'Z'
])
label_to_idx = {char: i for i, char in enumerate(ALPHABET)}
idx_to_label = {i: char for char, i in label_to_idx.items()}

X, y = [], []
for filename in os.listdir(DATASET_DIR):
    if filename.endswith('.png'):
        partes = filename.split('_')
        if len(partes) < 3:
            continue
        label = partes[1].upper()
        if label not in ALPHABET:
            continue
        path = os.path.join(DATASET_DIR, filename)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        X.append(img.reshape(IMG_SIZE, IMG_SIZE, 1))
        y.append(label_to_idx[label])

X = np.array(X)
y = to_categorical(np.array(y), num_classes=len(ALPHABET))

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, random_state=42)

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(len(ALPHABET), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=32,
          callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])

model.save('model.h5')
np.save('classes.npy', ALPHABET)
print("Modelo treinado e salvo como 'model.h5'")
