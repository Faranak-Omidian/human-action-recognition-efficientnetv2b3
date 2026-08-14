import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras.applications import EfficientNetV2B3
from tensorflow.keras import layers, Model

IMG, BATCH, EPOCHS = 160, 32, 2
d = load_dataset("Bingsu/Human_Action_Recognition")["train"]
names, y = d.features["labels"].names, np.array(d["labels"])
idx = np.arange(len(d))

train, temp = train_test_split(idx, test_size=.30, stratify=y, random_state=42)
val, test = train_test_split(temp, test_size=.50, stratify=y[temp], random_state=42)

def load(ids):
    X = [np.array(d[int(i)]["image"].convert("RGB").resize((IMG, IMG))) for i in ids]
    return np.array(X, dtype="float32"), y[ids]

Xtr, ytr = load(train)
Xv, yv = load(val)
Xt, yt = load(test)

print("Train:", len(Xtr), "Validation:", len(Xv), "Test:", len(Xt))

base = EfficientNetV2B3(
    include_top=False, weights="imagenet",
    input_shape=(IMG, IMG, 3)
)
base.trainable = False

inp = layers.Input((IMG, IMG, 3))
x = layers.RandomFlip("horizontal")(inp)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(.3)(x)
out = layers.Dense(len(names), activation="softmax")(x)

model = Model(inp, out)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    Xtr, ytr,
    validation_data=(Xv, yv),
    epochs=EPOCHS,
    batch_size=BATCH,
    shuffle=True
)

prob = model.predict(Xt, batch_size=BATCH)
yp = np.argmax(prob, axis=1)

print("\n===== FINAL RESULTS =====")
print("Accuracy :", accuracy_score(yt, yp))
print("Precision:", precision_score(yt, yp, average="weighted", zero_division=0))
print("Recall   :", recall_score(yt, yp, average="weighted", zero_division=0))
print("F1-score :", f1_score(yt, yp, average="weighted", zero_division=0))

plt.figure(figsize=(10,8))
sns.heatmap(confusion_matrix(yt, yp), annot=True, fmt="d",
            xticklabels=names, yticklabels=names, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("EfficientNetV2B3 - Confusion Matrix")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("B3_confusion_matrix.png", dpi=200)
plt.show()

plt.figure()
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Training / Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig("B3_accuracy.png", dpi=200)
plt.show()

plt.figure()
plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Training / Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig("B3_loss.png", dpi=200)
plt.show()

for ids, title, file in [
    (np.where(yp == yt)[0][:6], "Correct Predictions", "B3_correct.png"),
    (np.where(yp != yt)[0][:6], "Wrong Predictions", "B3_wrong.png")
]:
    plt.figure(figsize=(12,6))
    for j, i in enumerate(ids):
        plt.subplot(2,3,j+1)
        plt.imshow(Xt[i].astype("uint8"))
        plt.title(f"T: {names[yt[i]]}\nP: {names[yp[i]]}")
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(file, dpi=200)
    plt.show()

model.save("EfficientNetV2B3_final.keras")
print("\nDONE - Model saved.")