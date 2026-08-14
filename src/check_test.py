from datasets import load_dataset
import matplotlib.pyplot as plt

d = load_dataset("Bingsu/Human_Action_Recognition")

classes = d["test"].features["labels"].names

fig, ax = plt.subplots(2, 5, figsize=(15, 6))

for i, a in enumerate(ax.flat):
    x = d["test"][i]
    a.imshow(x["image"])
    a.set_title(classes[x["labels"]])
    a.axis("off")

plt.tight_layout()
plt.show()