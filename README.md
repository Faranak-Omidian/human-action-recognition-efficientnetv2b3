# Human Action Recognition using EfficientNetV2B3

A deep learning project for image-based human action recognition using transfer learning with an ImageNet-pretrained EfficientNetV2B3 model.

## Overview

This project explores human action recognition from images using a pretrained EfficientNetV2B3 convolutional neural network.

The EfficientNetV2B3 base model is used as a feature extractor, followed by a custom classification head for predicting different human action classes.

The experiment was designed with a lightweight training configuration to run under limited computational resources.

## Dataset

The project uses the `Bingsu/Human_Action_Recognition` dataset from Hugging Face.

Dataset:

https://huggingface.co/datasets/Bingsu/Human_Action_Recognition

The dataset contains images representing different types of human activities.

## Model

The project uses:

- EfficientNetV2B3
- ImageNet pretrained weights
- Transfer Learning
- Global Average Pooling
- Dropout
- Dense classification layer
- Softmax activation

### Model Architecture

```text
Input Image
    ↓
Resize to 160 × 160
    ↓
EfficientNetV2B3
(ImageNet pretrained)
    ↓
Global Average Pooling
    ↓
Dropout
    ↓
Dense Classification Layer
    ↓
Softmax
    ↓
Predicted Human Action
```

## Training Configuration

| Parameter | Value |
|---|---|
| Model | EfficientNetV2B3 |
| Pretrained Weights | ImageNet |
| Image Size | 160 × 160 |
| Batch Size | 32 |
| Epochs | 2 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Data Augmentation | Random Horizontal Flip |

The training configuration was intentionally kept lightweight because the experiment was performed under limited computational resources.

## Results

The model achieved the following results under the current experimental configuration:

| Metric | Score |
|---|---:|
| Accuracy | 66.67% |
| Precision | 66.30% |
| Recall | 66.61% |
| F1-score | 66.19% |

These results represent the current experimental setup and should not be interpreted as the maximum achievable performance of EfficientNetV2B3 on this dataset.

## Results Visualization

### Confusion Matrix

![Confusion Matrix](results/B3_confusion_matrix.png)

### Training and Validation Accuracy

![Training and Validation Accuracy](results/B3_accuracy.png)

### Training and Validation Loss

![Training and Validation Loss](results/B3_loss.png)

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
```

## How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the training script:

```bash
python src/train.py
```

## Limitations

The experiment was conducted with limited computational resources, so the training configuration uses only two epochs.

The reported results represent the current experimental setup and are not intended to represent the maximum performance of EfficientNetV2B3 on this dataset.

Further improvements could be achieved by using more training epochs, hyperparameter tuning, stronger data augmentation, and a more powerful computational environment.

## Future Improvements

- Increase the number of training epochs
- Fine-tune the pretrained EfficientNetV2B3 layers
- Apply additional data augmentation
- Perform hyperparameter optimization
- Evaluate the model on a larger or more diverse dataset
- Compare EfficientNetV2B3 with other CNN architectures
- Analyze per-class performance in greater detail

## Technologies

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Scikit-learn
- Hugging Face Datasets

## License

This project is intended for educational and research purposes.
