import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

# Load dataset

def load_att_faces(root='../dataset/att_faces'):
    X, y = [], []

    for person_dir in os.listdir(root):
        if not person_dir.startswith('s'):
          continue

        label = int(person_dir[1:]) - 1

        for fname in os.listdir(os.path.join(root, person_dir)):
            img = cv2.imread(os.path.join(root, person_dir, fname), cv2.IMREAD_GRAYSCALE)

            X.append(img.astype('float32') / 255.0)
            y.append(label)

    X = np.array(X)[..., np.newaxis]  # (400, 112, 92, 1)
    y = np.array(y)

    return X, y

X, y = load_att_faces()

# Split dataset for training and testing

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, stratify=y, random_state=42)

n_classes = len(np.unique(y))

print('n classes:', n_classes)

input_shape = X.shape[1:]

# Architecture 1

def build_model1():
    return models.Sequential([
        layers.Conv2D(32,
                      3,
                      padding='same',
                      kernel_regularizer=regularizers.l2(1e-4),
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dense(n_classes, activation='softmax')
    ])

# Architecture 2

def build_model2():
    return models.Sequential([
        layers.Conv2D(32, 3, padding='same', kernel_regularizer=regularizers.l2(1e-4),
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Conv2D(128, 3, padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dense(n_classes, activation='softmax')
    ])

# Architecture 3

def build_model3():
    inp = layers.Input(shape=input_shape)

    x = inp

    for filters in [32, 64, 128]:
        x = layers.Conv2D(filters, 3, padding='same',
                          kernel_regularizer=regularizers.l2(1e-4))(x)

        x = layers.BatchNormalization()(x)

        x = layers.ReLU()(x)

        x = layers.MaxPooling2D(2)(x)

        x = layers.Dropout(0.1)(x)

    x = layers.Flatten()(x)

    x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4))(x)

    x = layers.Dropout(0.1)(x)

    out = layers.Dense(n_classes, activation='softmax')(x)

    return models.Model(inputs=inp, outputs=out)


# Processing models


# Process model 1

model1 = build_model1()

model_1_name = "Arch1"

model1.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

hist1 = model1.fit(X_train,
                  y_train,
                  epochs=200,
                  batch_size=32,
                  validation_split=0.15,
                  verbose=2)

print('hist:', hist1.history.keys())
print('hist accuracy:', hist1.history['accuracy'])
print('hist loss:', hist1.history['loss'])
print('hist val_accuracy:', hist1.history['val_accuracy'])
print('hist val_loss:', hist1.history['val_loss'])

eval_res = model1.evaluate(X_test, y_test, verbose=0)

print(f'{model_1_name} → test acc: {eval_res[1]:.4f}, loss: {eval_res[0]:.4f}')
print(f'{model_1_name} → eval_res: {eval_res}')


# Process model 2

model2 = build_model2()

model_2_name = "Arch2"

model2.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

hist2 = model2.fit(X_train,
                   y_train,
                   epochs=200,
                   batch_size=32,
                   validation_split=0.15,
                   verbose=2)

print('hist:', hist2.history.keys())
print('hist accuracy:', hist2.history['accuracy'])
print('hist loss:', hist2.history['loss'])
print('hist val_accuracy:', hist2.history['val_accuracy'])
print('hist val_loss:', hist2.history['val_loss'])

eval_res = model2.evaluate(X_test, y_test, verbose=0)

print(f'{model_2_name} → test acc: {eval_res[1]:.4f}, loss: {eval_res[0]:.4f}')
print(f'{model_2_name} → eval_res: {eval_res}')


# Process model 3

model3 = build_model3()

model_3_name = "Arch3"

model3.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

hist3 = model3.fit(X_train,
                   y_train,
                   epochs=200,
                   batch_size=32,
                   validation_split=0.15,
                   verbose=2)

print('hist:', hist3.history.keys())
print('hist accuracy:', hist3.history['accuracy'])
print('hist loss:', hist3.history['loss'])
print('hist val_accuracy:', hist3.history['val_accuracy'])
print('hist val_loss:', hist3.history['val_loss'])

eval_res = model3.evaluate(X_test, y_test, verbose=0)

print(f'{model_3_name} → test acc: {eval_res[1]:.4f}, loss: {eval_res[0]:.4f}')
print(f'{model_3_name} → eval_res: {eval_res}')


# Plot: Confusion matrix

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test).argmax(axis=1)

    acc = accuracy_score(y_test, y_pred)

    err = 1 - acc

    cm = confusion_matrix(y_test, y_pred)

    return acc, err, cm


acc1, err1, cm1 = evaluate(model1, X_test, y_test)
acc2, err2, cm2 = evaluate(model2, X_test, y_test)
acc3, err3, cm3 = evaluate(model3, X_test, y_test)

print(f"Model1: acc={acc1:.3f}, err={err1:.3f}")
print(f"Model2: acc={acc2:.3f}, err={err2:.3f}")
print(f"Model3: acc={acc3:.3f}, err={err3:.3f}")

plt.figure(figsize=(15,4))

for i, cm in enumerate([cm1, cm2, cm3], start=1):
    plt.subplot(1,3,i)
    sns.heatmap(cm, cmap='Blues', square=True, cbar=False)
    plt.title(f'Confusion Matrix Model {i}')

plt.show()

# Plot: Training curves

for idx, hist in enumerate([hist1, hist2, hist3], start=1):
    plt.plot(hist.history['accuracy'], label=f'Model {idx}')

plt.legend()
plt.title('Training Accuracy over Epochs')
plt.xlabel('Epoch'); plt.ylabel('Accuracy')
plt.show()

# Plot: Validation curves

for idx, hist in enumerate([hist1, hist2, hist3], start=1):
    plt.plot(hist.history['val_accuracy'], label=f'Model {idx}')

plt.legend()
plt.title('Validation Accuracy over Epochs')
plt.xlabel('Epoch'); plt.ylabel('Validation Accuracy')
plt.show()