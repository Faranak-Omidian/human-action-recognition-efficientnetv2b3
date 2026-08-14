from datasets import load_dataset
import os

d = load_dataset("Bingsu/Human_Action_Recognition")

classes = d["train"].features["labels"].names

for split in ["train", "test"]:
    for i, item in enumerate(d[split]):
        label = classes[item["labels"]]
        folder = fr"C:\Users\User\dataset\{split}\{label}"
        os.makedirs(folder, exist_ok=True)
        item["image"].convert("RGB").save(
            os.path.join(folder, f"{i}.jpg")
        )

print("DONE")