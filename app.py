import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

@st.cache_resource
def load_model():
    model = models.resnet18()
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load("model.pth", map_location="cpu"))
    return model.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

st.title("Visual Defect Inspector")
threshold = st.slider("Rejection threshold", 0.05, 0.95, 0.5)
file = st.file_uploader("Upload a part photo", type=["jpg", "jpeg", "png"])
if file:
    bgr = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    edges = cv2.Canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 50, 150)
    left, right = st.columns(2)
    left.image(rgb, caption="Input")
    right.image(edges, caption="Edges (OpenCV, for viewing)")
    with torch.no_grad():
        p = torch.softmax(load_model()(tf(Image.fromarray(rgb)).unsqueeze(0)), 1)[0, 0].item()
    if p >= threshold:
        st.error(f"FAIL: defect probability {p:.1%}")
    else:
        st.success(f"PASS: defect probability {p:.1%}")
