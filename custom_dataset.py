import torch
import pandas as pd
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

class Data(Dataset):
    def __init__(self, data_dir, transform):
        self.df = pd.read_csv(data_dir)
        self.df = self.df.dropna(subset=['Center'])
        #self.mask = self.df['Steering'] > -0.03 and self.df['Steering'] < 0.03
        #self.mask = self.df['Steering'].abs() > 0.03
        self.df = self.df[['Center', 'Steering', 'Throttle', 'Brake']]
        #self.df = self.df[self.mask]
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        #img_path = f"/media/dev-mk2/Expansion/First_trial_make_it_happen/{df["Center"][idx]}"
        img_path = str(self.df["Center"][idx])
        
        centre_img = self.transform(Image.open(img_path).convert("RGB"))
        steering = torch.tensor((self.df["Steering"].values)[idx], dtype = torch.float32)
        throttle = torch.tensor((self.df["Throttle"].values)[idx], dtype = torch.float32)
        brake = torch.tensor((self.df["Brake"].values)[idx], dtype = torch.float32)

        return {"Center_cam":centre_img, "Steering":steering, "Throttle":throttle, "Brake":brake}

'''
transform = transforms.Compose((
    transforms.Resize((224, 224)),
    transforms.ToTensor()
))

dataset = Data("/media/dev-mk2/Expansion/First_trial_make_it_happen/driving_log.csv", transform)

dataloader = DataLoader(dataset, batch_size = 32, shuffle = True)

for batch in dataloader:
    print(batch["Center_cam"].shape)
    print(batch["Steering"].shape)
    print(batch["Throttle"].shape)
    print(batch["Brake"].shape)
    break
'''