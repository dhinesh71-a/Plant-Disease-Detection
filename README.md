
# Plant Disease Detection Using Deep Learning

## Overview

This project uses a ResNet18 convolutional neural network to identify plant diseases from leaf images.

The model classifies images into 38 plant disease and healthy-leaf categories.

## Dataset

- Dataset: PlantVillage
- Total images: 54,305
- Number of classes: 38
- Training split: 70%
- Validation split: 15%
- Testing split: 15%

## Model

- Architecture: ResNet18
- Framework: PyTorch
- Input image size: 224 × 224
- Optimizer: Adam
- Loss function: Cross Entropy Loss
- Training epochs: 5

## Results

| Metric | Result |
|---|---:|
| Best validation accuracy | 99.37% |
| Test accuracy | 99.25% |
| Test loss | 0.0234 |
| Macro F1-score | 98.92% |
| Classes | 38 |

## Application

The project includes a Gradio interface where users can upload a leaf image and receive the top three predicted classes.

## Technologies Used

- Python
- PyTorch
- Torchvision
- Gradio
- Pillow
- Google Colab

## Disclaimer

This project is an educational machine learning prototype. Predictions are not a substitute for professional agricultural diagnosis. Performance on real-world field photographs may differ from performance on the PlantVillage test dataset.
