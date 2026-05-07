"""
================================================
  Horses or Humans — Binary Classifier
================================================

WHAT THIS DOES:
  - Downloads the Horses or Humans dataset from Kaggle
  - Loads and labels images based on filename (horse/human)
  - Splits data: 10% test → 70% train / 20% validate from remaining
  - Builds and trains a CNN binary classifier with Softmax output
  - Displays training history and confusion matrix

INSTRUCTIONS:
    Once the dataset has been downloaded, please combine them all into one directory.
    The logic that reads the dataset is expecting this. It will treat the filename as
    the label. You may opt to change this if you wish. 
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
import kagglehub

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

import tensorflow as tf
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Activation
from keras.optimizers import Adam


# ── GPU Configuration ──────────────────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
device = "/GPU:0" if gpus else "/CPU:0"
print(f"Using device: {device}")
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)


# ── Hyperparameters — STUDENTS: THIS IS YOUR TASK ─────────────────────────────
IMAGE_SIZE    = (150, 150)   # [HYPERPARAMETER] Input image size
LEARNING_RATE = 0.0001        # How fast the model learns
BATCH_SIZE    = 32           # Images processed per step
EPOCHS        = 10           # How many times to go through the dataset
DROPOUT_RATE  = 0.3          # Fraction of neurons to randomly drop

# ── Step 1: Download Dataset ───────────────────────────────────────────────────
print("\nDownloading dataset...")
path = r"C:\\Users\\LEO\Downloads\\dataset"
print("=" * 52)
print(f"  Dataset saved to: {path}")
print("=" * 52)
input("\nDataset downloaded! Check the path above, then press Enter to continue...")


# ── Step 2: Load All Images from a Single Folder ───────────────────────────────
def load_images(base_path):
    images = []
    labels = []
    label_names = {0: "Horse", 1: "Human"}

    print("\nLoading images...")
    for root, dirs, files in os.walk(base_path):
        for filename in files:
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            filepath = os.path.join(root, filename)
            img = cv2.imread(filepath)

            if img is None:
                continue

            # Resize to target size
            img = cv2.resize(img, IMAGE_SIZE)

            # Normalize pixel values to 0-1
            img = img / 255.0

            # Assign label from filename
            name = filename.lower()
            if 'horse' in name:
                label = 0
            elif 'human' in name:
                label = 1
            else:
                continue  # skip if label can't be determined

            images.append(img)
            labels.append(label)

    print(f"  Loaded {len(images)} images total")
    print(f"  Horses : {labels.count(0)}")
    print(f"  Humans : {labels.count(1)}")
    return np.array(images), np.array(labels)


images, labels = load_images(path)


# ── Step 3: Randomize then Split ───────────────────────────────────────────────
print("\nRandomizing and splitting dataset...")

# Combine and shuffle
combined = list(zip(images, labels))
random.shuffle(combined)
images, labels = zip(*combined)
images = np.array(images)
labels = np.array(labels)

total = len(images)

# Pull test set first (10%)
test_split  = int(total * 0.10)
test_x      = images[:test_split]
test_y      = labels[:test_split]

# Remaining 90% → 70% train / 20% validate
remaining_x = images[test_split:]
remaining_y = labels[test_split:]

train_split  = int(len(remaining_x) * (70/90))
train_x      = remaining_x[:train_split]
train_y      = remaining_y[:train_split]
valid_x      = remaining_x[train_split:]
valid_y      = remaining_y[train_split:]

print(f"  Total   : {total}")
print(f"  Train   : {len(train_x)} ({len(train_x)/total*100:.1f}%)")
print(f"  Valid   : {len(valid_x)} ({len(valid_x)/total*100:.1f}%)")
print(f"  Test    : {len(test_x)}  ({len(test_x)/total*100:.1f}%)")


# ── Step 4: Build the Model ────────────────────────────────────────────────────
print("\nBuilding model...")

input_data = Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name='input')

# ── Convolutional Block 1 ──────────────────────────────────────────────────────
inner = Conv2D(32, (3, 3), padding='same', kernel_initializer='he_normal', name='conv1')(input_data)
inner = BatchNormalization()(inner)
inner = Activation('relu')(inner)
inner = MaxPooling2D(pool_size=(2, 2), name='max1')(inner)

# ── Convolutional Block 2 ──────────────────────────────────────────────────────
inner = Conv2D(64, (3, 3), padding='same', kernel_initializer='he_normal', name='conv2')(inner)
inner = BatchNormalization()(inner)
inner = Activation('relu')(inner)
inner = MaxPooling2D(pool_size=(2, 2), name='max2')(inner)
inner = Dropout(DROPOUT_RATE)(inner)

# ── Convolutional Block 3 ──────────────────────────────────────────────────────
inner = Conv2D(128, (3, 3), padding='same', kernel_initializer='he_normal', name='conv3')(inner)
inner = BatchNormalization()(inner)
inner = Activation('relu')(inner)
inner = MaxPooling2D(pool_size=(2, 2), name='max3')(inner)
inner = Dropout(DROPOUT_RATE)(inner)

# ── Flatten and Dense Layers ───────────────────────────────────────────────────
inner = Flatten(name='flatten')(inner)
inner = Dense(256, activation='relu', kernel_initializer='he_normal', name='dense1')(inner)
inner = Dropout(DROPOUT_RATE)(inner)

# ── Output Layer — Softmax over 2 classes ─────────────────────────────────────
output = Dense(2, activation='softmax', name='output')(inner)

model = Model(inputs=input_data, outputs=output)
model.summary()


# ── Step 5: Compile ────────────────────────────────────────────────────────────
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# ── Step 6: Train ──────────────────────────────────────────────────────────────
print(f"\nBeginning training using {device}!")
with tf.device(device):
    history = model.fit(
        train_x, train_y,
        validation_data=(valid_x, valid_y),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
print("\nTraining complete!")


# ── Step 7: Evaluate on Test Set ──────────────────────────────────────────────
print("\nEvaluating on test set...")
test_loss, test_accuracy = model.evaluate(test_x, test_y, verbose=0)
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy*100:.2f}%")


# ── Step 8: Plot Training History ─────────────────────────────────────────────
print("\nPlotting training history...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Training History', fontsize=14)

# Accuracy
ax1.plot(history.history['accuracy'], label='Train Accuracy')
ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
ax1.set_title('Accuracy per Epoch')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True)

# Loss
ax2.plot(history.history['loss'], label='Train Loss')
ax2.plot(history.history['val_loss'], label='Val Loss')
ax2.set_title('Loss per Epoch')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150)
plt.show()
print("  Saved to training_history.png")


# ── Step 9: Confusion Matrix ───────────────────────────────────────────────────
print("\nGenerating confusion matrix...")

preds = model.predict(test_x, verbose=0)
pred_labels = np.argmax(preds, axis=1)

cm = confusion_matrix(test_y, pred_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Horse', 'Human'])

fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(ax=ax, colorbar=False, cmap='Blues')
ax.set_title(f'Confusion Matrix (Test Accuracy: {test_accuracy*100:.2f}%)')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("  Saved to confusion_matrix.png")


# ── Step 10: Save Model ────────────────────────────────────────────────────────
model.save("HorsesOrHumans.keras")
print("\nModel saved as HorsesOrHumans.keras")
print("\nDone!")