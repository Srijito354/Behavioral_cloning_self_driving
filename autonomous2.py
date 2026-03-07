from gevent import monkey
monkey.patch_all()  # MUST be first

import socketio
import base64
import torch
from PIL import Image
from io import BytesIO
from flask import Flask
from torchvision import transforms
from Model import Modela
import gevent.pywsgi
from geventwebsocket.handler import WebSocketHandler

#sio = socketio.Server(async_mode='gevent_uwsgi' if False else 'gevent', logger=True)
sio = socketio.Server(async_mode='gevent', logger=True, engineio_logger=True)
app = socketio.WSGIApp(sio, Flask(__name__))

speed_limit = 10

model = Modela()
#model.load_state_dict(torch.load("little_bit_unfreezed_models/fine_tuned_resnet_30.pt")) # Best model, so far (6th March, 20:52 IST)
model.load_state_dict(torch.load("Cant_care/fine_tuned_resnet_400.pt"))
model.eval()

transform = transforms.Compose((
    transforms.Lambda(lambda img: img.crop((0, 60, img.width, img.height - 25))),
    transforms.Resize((224, 224)),
    #transforms.CenterCrop((60, 60)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
))

'''
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
'''

def send_control(steering, throttle):
    print("Sending!")
    sio.emit('steer', data={
        'steering_angle': str(steering),
        'throttle':       str(throttle),
        #'brake': str(brake)
    }, namespace='/')

@sio.on('connect', namespace='/')
def connect(sid, environ):
    print("Simulator connected!", sid)
    send_control(0, 0)

@sio.on('telemetry', namespace='/')
def telemetry(sid, data):
    if data:
        speed = float(data['speed'])
        #img = Image.open(BytesIO(base64.b64decode(data['image']))).convert("RGB")
        img = Image.open(BytesIO(base64.b64decode(data['image']))).convert("RGB")
        img_tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            out = model(img_tensor)

        steering = float(torch.tanh(out[:, 0]).item())
        #steering = float(out[:, 0].item())
        throttle = float(torch.tanh(out[:, 1]).item())
        throttle = throttle - speed / speed_limit
        #throttle = 0.3
        brake = float(out[:, 2].item())

        print(f"Steering: {steering:.4f} | Throttle: {throttle:.4f} | Speed: {speed:.2f}")
        #print(f"RAW output: {out}")
        send_control(steering, throttle)

'''
@sio.on('telemetry', namespace='/')
def telemetry(sid, data):
    print("TELEMETRY RECEIVED")

    steering = 0.0
    throttle = 0.5

    print("FORCING CONTROL")
    send_control(steering, throttle)
'''

'''
def send_control(steering, throttle):
    sio.emit('steer', data={
        'steering_angle': str(steering),
        'throttle':       str(throttle)
    }, namespace='/')  # ✅ explicitly target the right namespace
'''

if __name__ == '__main__':
    print("Listening on port 4567...")
    server = gevent.pywsgi.WSGIServer(
        ('', 4567),
        app,
        handler_class=WebSocketHandler
    )
    server.serve_forever()