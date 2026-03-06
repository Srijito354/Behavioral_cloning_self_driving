import torch
import pandas as pd
import torch.nn as nn
from Model import Modela
from PIL import Image
from custom_dataset import Data
from torchvision import transforms

df = pd.read_csv("driving_log.csv")

transform = transforms.Compose((
    transforms.Resize((224, 224)),
    transforms.ToTensor()
))

model = Modela()
model.load_state_dict(torch.load("fine_tuned_resnet5.pt"))

for center_cam_pov in df["Center"]:
    img = Image.open(center_cam_pov).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)

    out = model(img_tensor)

    steering, throttle, brake = out[:, 0], out[:, 1], out[:, 2]

    print("Steering: ", steering.item(), "Throttle: ", throttle.item(), "Brake: ", brake.item())
    break