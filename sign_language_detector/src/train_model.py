import tensorflow as tf
from tensorflow.keras import layers, models 

data_dir = "data"
img_size = 64
batch_size = 32
epochs = 10
save_model_path = "sign_language_model.h5"
print("Loading images from folders...")

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    image_size=(img_size, img_size),
    batch_size=batch_size,
    validation_split=0.2,
    subset="training",
    seed=123,
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    image_size=(img_size, img_size),
    batch_size=batch_size,
    validation_split=0.2,
    subset="validation",
    seed=123,
)

classes = train_ds.class_names

#scale image to 0-1
rescale = layers.Rescaling(1.0 / 255)
train_ds = train_ds.map(lambda imgs, labels: (rescale(imgs), labels))
val_ds = val_ds.map(lambda imgs, labels: (rescale(imgs), labels))

model = models.Sequential()
model.add(layers.Input(shape=(img_size, img_size, 3)))
model.add(layers.Conv2D(16, (3, 3), activation="relu"))
model.add(layers.MaxPooling2D())
model.add(layers.Conv2D(32, (3, 3), activation="relu"))
model.add(layers.MaxPooling2D())
model.add(layers.Flatten())
model.add(layers.Dense(64, activation="relu"))
model.add(layers.Dense(len(classes), activation="softmax"))

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

print("Starting training...")
history = model.fit(train_ds, validation_data=val_ds, epochs=epochs)
print("Training complete.")

model.save(save_model_path)
print("Saved model to", save_model_path)


train_acc = history.history["accuracy"][-1]
val_acc = history.history["val_accuracy"][-1]
print(f"Final train acc: {train_acc:.4f}")
print(f"Final acc: {val_acc:.4f}")

