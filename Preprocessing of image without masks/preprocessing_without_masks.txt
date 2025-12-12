# 1. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 2. Imports
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import logging
from tensorflow import keras
from keras import layers, applications
from keras.utils import image_dataset_from_directory
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from skimage.filters import gaussian

logging.getLogger("tensorflow").setLevel(logging.ERROR)

# 3. Parameters
dataset_directory = "/content/drive/MyDrive/dataset1"
batch_size = 16
img_size = (512, 512)
num_classes = 3
epochs_stage1 = 30
epochs_stage2 = 70

# 4. Preprocessing function
def smart_preprocessing(images, labels):
    def np_smart(x):
        x_out = np.zeros((x.shape[0], img_size[0], img_size[1], 3), dtype=np.float32)
        for i in range(x.shape[0]):
            img = x[i, :, :, 0] / 255.0
            
            # Gaussian denoising
            img_denoised = gaussian(img, sigma=0.5)
            
            # Homomorphic filter
            img_log = np.log1p(img_denoised)
            img_lowpass = gaussian(img_log, sigma=30)
            img_homomorphic = np.exp(img_log - img_lowpass)
            img_homomorphic = np.clip(img_homomorphic, 0, 1)
            
            # Z-score normalization
            mean = np.mean(img_homomorphic)
            std = np.std(img_homomorphic)
            img_norm = (img_homomorphic - mean) / (std + 1e-7)
            img_norm = np.clip(img_norm, -1.0, 1.0)

            img_rgb = np.stack([img_norm]*3, axis=-1)
            x_out[i] = img_rgb

        return x_out

    images = tf.numpy_function(np_smart, [images], tf.float32)
    images = tf.ensure_shape(images, [None, img_size[0], img_size[1], 3])
    return images, labels

# 5. Dataset
AUTOTUNE = tf.data.AUTOTUNE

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
).map(lambda x, y: (tf.image.grayscale_to_rgb(x), y), num_parallel_calls=AUTOTUNE)
train_dataset = train_dataset.map(smart_preprocessing, num_parallel_calls=AUTOTUNE)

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
).map(lambda x, y: (tf.image.grayscale_to_rgb(x), y), num_parallel_calls=AUTOTUNE)
val_dataset = val_dataset.map(smart_preprocessing, num_parallel_calls=AUTOTUNE)

# Augmentation
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
])

train_dataset = train_dataset.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
train_dataset = train_dataset.prefetch(AUTOTUNE)
val_dataset = val_dataset.prefetch(AUTOTUNE)

# 6. Class weights
class_counts = {0: 437, 1: 210, 2: 133}
total = sum(class_counts.values())
class_weight_dict = {i: total / (num_classes * count) for i, count in class_counts.items()}

# 7. Model
base_model = applications.Xception(weights='imagenet', include_top=False, input_shape=(512, 512, 3))
base_model.trainable = False

inputs = keras.Input(shape=(512, 512, 3))
x = layers.Rescaling(1./127.5, offset=-1)(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = layers.Dropout(0.3)(x)  # Less dropout to preserve fine details
outputs = layers.Dense(num_classes, activation='softmax')(x)
model = keras.Model(inputs, outputs)

# 8. Callbacks
early_stop = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=20, restore_best_weights=True)
reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-6)

# 9. Phase 1
model.compile(optimizer=keras.optimizers.Adam(1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history1 = model.fit(train_dataset, validation_data=val_dataset,
                     epochs=epochs_stage1, class_weight=class_weight_dict,
                     callbacks=[early_stop, reduce_lr])

# 10. Phase 2 (fine-tuning)
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

steps_per_epoch = len(train_dataset)
lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=3e-5,
    decay_steps=steps_per_epoch * epochs_stage2,
    alpha=1e-6
)

model.compile(optimizer=keras.optimizers.Adam(lr_schedule),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history2 = model.fit(train_dataset, validation_data=val_dataset,
                     epochs=epochs_stage2, class_weight=class_weight_dict,
                     callbacks=[early_stop])

# 11. Evaluate
label_list, pred_list = [], []
for img, lab in val_dataset:
    y_true = np.argmax(lab.numpy(), axis=1)
    preds = np.argmax(model.predict(img), axis=1)
    label_list.extend(y_true)
    pred_list.extend(preds)

labels = np.array(label_list)
pred = np.array(pred_list)
print(f'Overall accuracy: {accuracy_score(labels, pred)*100:.2f}%')

cm = confusion_matrix(labels, pred, normalize='true')
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Benign', 'Malignant', 'Normal'])
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax)
plt.title("Normalized confusion matrix")
plt.show()

# 12. History plots
def merge_histories(h1, h2):
    return {k: h1.history[k] + h2.history.get(k, []) for k in h1.history}

history = merge_histories(history1, history2)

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
# Accuracy is 85%