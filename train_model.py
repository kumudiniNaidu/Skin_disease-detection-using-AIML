import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG = 224
BATCH = 2
EPOCHS = 5

train_datagen = ImageDataGenerator(rescale=1./255)

train = train_datagen.flow_from_directory(
    "dataset",
    target_size=(IMG, IMG),
    batch_size=BATCH,
    class_mode="categorical"
)

model = models.Sequential([
    layers.Conv2D(32,(3,3),activation="relu",input_shape=(IMG,IMG,3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64,(3,3),activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128,activation="relu"),
    layers.Dense(train.num_classes,activation="softmax")
])

model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

model.fit(train, epochs=EPOCHS)

model.save("skin_disease_model.h5")

print("MODEL SAVED ✅")
