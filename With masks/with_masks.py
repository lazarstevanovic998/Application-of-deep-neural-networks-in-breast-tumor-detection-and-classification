# Import libraries
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import logging
from tensorflow import keras
from keras import layers, models, applications
from keras.utils import image_dataset_from_directory
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight
import os

# turn off unnecessary logs
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# Path to dataset
dataset_directory = "D:\\etf\\master studije\\Sistemi odlucivanja u medicini\\dataset1 with masks"

# Loading dataset
train_dataset = image_dataset_from_directory(
    dataset_directory,
    labels='inferred',
    label_mode='categorical',
    color_mode='grayscale',
    batch_size=16, 
    image_size=(300, 300),
    shuffle=True,
    seed=123,
    validation_split=0.2,
    subset='training',
    interpolation='bilinear',
)

validation_dataset = image_dataset_from_directory(
    dataset_directory,
    labels='inferred',
    label_mode='categorical',
    color_mode='grayscale',
    batch_size=16, 
    image_size=(300, 300),
    shuffle=True,
    seed=123,
    validation_split=0.2,
    subset='validation',
    interpolation='bilinear',
)

classes = train_dataset.class_names

# Class calculation
total_labels = []
for _, labels in train_dataset:
    total_labels.extend(np.argmax(labels.numpy(), axis=1))
total_labels = np.array(total_labels)
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(total_labels),
    y=total_labels)
class_weights[0] *= 1.2  # Benign
class_weights[1] *= 1.1  # Malignant
class_weight_dict = {i: w for i, w in enumerate(class_weights)}

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)

# Augmentation
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2)
])

# Pretrained base model
base_model = applications.MobileNetV2(
    weights='imagenet',
    input_shape=(300, 300, 3),
    include_top=False
)
base_model.trainable = False

# Input and processing
inputs = keras.Input(shape=(300, 300, 1))
x = data_augmentation(inputs)
x = layers.Concatenate()([x, x, x])
x = layers.Rescaling(1./127.5, offset=-1)(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)

# Custom layers
x = layers.Dense(512)(x)
x = layers.BatchNormalization()(x)
x = layers.ReLU()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(len(classes), activation='softmax')(x)
model = models.Model(inputs, outputs)

# Learning rate i callbacks
learning_rate = 1e-4
reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=5, restore_best_weights=True)

model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Training of the frozen part
history = model.fit(
    train_dataset,
    epochs=20,
    validation_data=validation_dataset,
    class_weight=class_weight_dict,
    callbacks=[reduce_lr, early_stop]
)

# Finetuning
base_model.trainable = True
model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history_fine = model.fit(
    train_dataset,
    epochs=10,
    validation_data=validation_dataset,
    class_weight=class_weight_dict,
    callbacks=[reduce_lr, early_stop]
)

# Evaluation
label_list, pred_list = [], []
for img, lab in validation_dataset:
    labels_numpy = np.argmax(lab.numpy(), axis=1)
    predictions = model.predict(img)
    pred_indices = np.argmax(predictions, axis=1)
    label_list.extend(labels_numpy)
    pred_list.extend(pred_indices)

labels = np.array(label_list)
pred = np.array(pred_list)
accuracy = 100 * accuracy_score(labels, pred)
print('The accuracy of the model is: {:.2f}%'.format(accuracy))

# Confusion matrix
cm = confusion_matrix(labels, pred, normalize='true')
cm_display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
fig, ax = plt.subplots(figsize=(10, 10))
cm_display.plot(ax=ax)
plt.show()

# Merge histories
acc = history.history['accuracy'] + history_fine.history['accuracy']
val_acc = history.history['val_accuracy'] + history_fine.history['val_accuracy']
loss = history.history['loss'] + history_fine.history['loss']
val_loss = history.history['val_loss'] + history_fine.history['val_loss']

# Performance graph
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Training accuracy')
plt.plot(val_acc, label='Validation accuracy', linestyle='dashed')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Accuracy of the model during the training')

plt.subplot(1, 2, 2)
plt.plot(loss, label='Training loss')
plt.plot(val_loss, label='Validation loss', linestyle='dashed')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss of the model during the training')

plt.show()
# Accuracy was 87%