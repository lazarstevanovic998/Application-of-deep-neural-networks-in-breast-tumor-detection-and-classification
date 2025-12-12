# Launch Google Drive
from google.colab import drive
drive.mount('/content/drive')

#  Import libraries
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import logging
from tensorflow import keras
from keras import layers, models, applications
from keras.utils import image_dataset_from_directory
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

#  Turn off unnecessary logs
logging.getLogger("tensorflow").setLevel(logging.ERROR)

#  Parameters
dataset_directory = "/content/drive/MyDrive/dataset1"
batch_size = 16
img_size = (512, 512)
num_classes = 3
epochs_stage1 = 50
epochs_stage2 = 30

#  Dataset for validation without augmentation
val_dataset = image_dataset_from_directory(
    dataset_directory,
    labels='inferred',
    label_mode='categorical',
    color_mode='grayscale',
    batch_size=batch_size,
    image_size=img_size,
    shuffle=True,
    seed=123,
    validation_split=0.2,
    subset='validation',
)

#  Augmentacija + RGB konverzija
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])

def preprocess_and_augment(image, label):
    image = tf.image.grayscale_to_rgb(image)
    image = data_augmentation(image)
    return image, label

train_dataset = image_dataset_from_directory(
    dataset_directory,
    labels='inferred',
    label_mode='categorical',
    color_mode='grayscale',
    batch_size=batch_size,
    image_size=img_size,
    shuffle=True,
    seed=123,
    validation_split=0.2,
    subset='training',
).map(preprocess_and_augment)

#  Memory optimization
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.prefetch(AUTOTUNE)
val_dataset = val_dataset.map(lambda x, y: (tf.image.grayscale_to_rgb(x), y)).prefetch(AUTOTUNE)

#  Manual weights class
class_counts = {0: 437, 1: 210, 2: 133}
total = sum(class_counts.values())
class_weight_dict = {i: total / (num_classes * count) for i, count in class_counts.items()}

#  Model: Xception
base_model = applications.Xception(weights='imagenet', include_top=False, input_shape=(512, 512, 3))
base_model.trainable = False

inputs = keras.Input(shape=(512, 512, 3))
x = layers.Rescaling(1./127.5, offset=-1)(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)
model = keras.Model(inputs, outputs)

#  Callbacks
early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

#  Phase 1 – frozen base
model.compile(optimizer=keras.optimizers.Adam(1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history1 = model.fit(train_dataset, validation_data=val_dataset,
                     epochs=epochs_stage1, class_weight=class_weight_dict,
                     callbacks=[early_stop, reduce_lr])

#  Fase 2 – fine-tuning
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

steps_per_epoch = len(train_dataset)
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=5*1e-5,
    decay_steps=steps_per_epoch * epochs_stage2,
    alpha=1e-6
)

model.compile(optimizer=keras.optimizers.Adam(lr_schedule),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history2 = model.fit(train_dataset, validation_data=val_dataset,
                     epochs=epochs_stage2, class_weight=class_weight_dict,
                     callbacks=[early_stop])

#  Merge histories
def merge_histories(h1, h2):
    return {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}

history = merge_histories(history1, history2)

#  Evaluation
label_list, pred_list = [], []
for img, lab in val_dataset:
    y_true = np.argmax(lab.numpy(), axis=1)
    preds = np.argmax(model.predict(img), axis=1)
    label_list.extend(y_true)
    pred_list.extend(preds)

labels = np.array(label_list)
pred = np.array(pred_list)
acc_score = accuracy_score(labels, pred) * 100
print(f'Overall accuracy: {acc_score:.2f}%')

#  Confusion matrix
cm = confusion_matrix(labels, pred, normalize='true')

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Benign', 'Malignant', 'Normal'])
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax)
plt.title("Normalized confusion matrix")
plt.show()

#  Performance graph
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history['accuracy'], label='Training accuracy')
plt.plot(history['val_accuracy'], label='Validation accuracy', linestyle='dashed')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Precision during training')

plt.subplot(1, 2, 2)
plt.plot(history['loss'], label='Training loss')
plt.plot(history['val_loss'], label='Validation loss', linestyle='dashed')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss during training')
plt.tight_layout()
plt.show()
# Accuracy is 87%