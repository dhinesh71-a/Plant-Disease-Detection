
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import gradio as gr
import json
import os

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "plant_disease_model.pth")
CLASS_PATH = os.path.join(BASE_DIR, "data", "class_names.json")

# Load class names
with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

# Load model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Prediction function
def predict_disease(image):

    if image is None:
        return {}

    image = image.convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)

        top_probs, top_indices = torch.topk(
            probabilities, 3, dim=1
        )

    results = {}

    for probability, index in zip(top_probs[0], top_indices[0]):
        name = class_names[index.item()]
        name = name.replace("___", " - ").replace("_", " ")

        results[name] = float(probability.item())

    return results

# Gradio interface
demo = gr.Interface(
    fn=predict_disease,
    inputs=gr.Image(type="pil", label="Upload Plant Leaf Image"),
    outputs=gr.Label(num_top_classes=3, label="Predictions"),
    title="Plant Disease Detection",
    description=(
        "Upload a plant leaf image to identify possible diseases "
        "using a ResNet18 deep learning model trained on 38 classes."
    )
)

if __name__ == "__main__":
    demo.launch()
