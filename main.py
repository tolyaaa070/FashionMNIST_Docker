import io
import torch
import torch.nn as nn
import uvicorn
from torchvision import transforms
from fastapi import FastAPI , HTTPException,UploadFile , File
from PIL import Image

fashion_app = FastAPI()

class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1 ,16 , kernel_size=3 , padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 14 * 14 , 64),
        nn.ReLU(),
        nn.Linear(64 ,10)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28,28)),
    transforms.ToTensor()
])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.to(device)
model.eval()
classes =  ['T-shirt/top','Trouser','Pullover','Dress','Coat' , 'Sandal','Shirt','Sneaker','Bag','Ankle boot']

@fashion_app.post('/predict/')
async def predict_mnist(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code = 400 , detail= 'файл пустой')
        img_open = Image.open(io.BytesIO(data))
        img_ten = transform(img_open).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_ten)
            pred = y_pred.argmax(dim =1).item()
            return {
                'class': classes[pred]

            }


    except HTTPException as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == '__main__':
    uvicorn.run(fashion_app, host='127.0.0.1' , port=8000)

