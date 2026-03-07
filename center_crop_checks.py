# Some diagnostic shit... Don't rub your heads aroud this one.

from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from custom_dataset import Data, DataLoader

transform = transforms.Compose((
    transforms.CenterCrop((60, 60)),
    #transforms.Lambda(lambda img: img.crop((0, 60, img.width, img.height - 25))),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
))

dataset = Data("driving_log.csv", transform)

dataloader = DataLoader(dataset, batch_size = 32, shuffle = True)

for batch in dataloader:
    img_tensor = batch["Center_cam"][0].squeeze(0)
    print(img_tensor.shape)
    img = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
    plt.imshow(img)
    plt.show()
    break