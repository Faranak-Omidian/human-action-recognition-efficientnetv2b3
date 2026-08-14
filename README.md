# Human Action Recognition using EfficientNetV2B3

A deep learning project for human action recognition using transfer learning with an ImageNet-pretrained EfficientNetV2B3 model.

## Overview

This project explores image-based human action recognition using a pretrained EfficientNetV2B3 model.

The base model is used as a frozen feature extractor, followed by a custom classification head for recognizing different human actions.

The experiment was designed to run under limited computational resources using a lightweight training configuration.

## Dataset

The project uses the `Bingsu/Human_Action_Recognition` dataset from Hugging Face.

Dataset:
https://huggingface.co/datasets/Bingsu/Human_Action_Recognition

## Model

- EfficientNetV2B3
- ImageNet pretrained weights
- Transfer Learning
- Global Average Pooling
- Dropout
- Softmax classification layer

## Training Configuration

- Image size: 160 × 160
- Batch size: 32
- Epochs: 2
- Data augmentation: Random horizontal flip
- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy

## Results

| Metric | Score |
|---|---:|
| Accuracy | 66.67% |
| Precision | 66.30% |
| Recall | 66.61% |
| F1-score | 66.19% |

## Results Visualization

### Confusion Matrix

![Confusion Matrix](results/B3_confusion_matrix.png)

### Training and Validation Accuracy

![Accuracy](results/B3_accuracy.png)

### Training and Validation Loss

![Loss](results/B3_loss.png)

### Correct Predictions

![Correct Predictions](results/B3_correct.png)

### Wrong Predictions

![Wrong Predictions](results/B3_wrong.png)

## Project Structure

```text
human-action-recognition-efficientnetv2b3/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── train.py
│   ├── check_test.py
│   └── prepare_dataset.py
│
└── results/
    ├── B3_accuracy.png
    ├── B3_confusion_matrix.png
    ├── B3_correct.png
    ├── B3_loss.png
    └── B3_wrong.png



How to Run

Install the required dependencies:

pip install -r requirements.txt

Then run:

python src/train.py
### Limitations

The experiment was conducted with limited computational resources, so the training configuration uses only two epochs.

The reported results represent the current experimental setup and are not intended to represent the maximum performance of EfficientNetV2B3 on this dataset.
