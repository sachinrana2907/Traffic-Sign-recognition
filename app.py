from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from model import TrafficSignCNN

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="centered")
st.title("🚦 Traffic Sign Recognition")
st.write("Upload a traffic-sign image. The trained CNN model predicts its category.")

CLASS_NAMES = [
    "Speed limit (20 km/h)", "Speed limit (30 km/h)", "Speed limit (50 km/h)",
    "Speed limit (60 km/h)", "Speed limit (70 km/h)", "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)", "Speed limit (100 km/h)", "Speed limit (120 km/h)",
    "No passing", "No passing for vehicles over 3.5 tonnes", "Right-of-way at the next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5 tonnes prohibited",
    "No entry", "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all speed and passing limits",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left", "Roundabout mandatory",
    "End of no passing", "End of no passing by vehicles over 3.5 tonnes"
]
MODEL_PATH = Path("models/traffic_sign_cnn.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model = TrafficSignCNN(num_classes=checkpoint.get("num_classes", 43))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model

model = load_model()
if model is None:
    st.warning("The trained model is not available yet. Follow the README: install packages, then run `python train.py`.")
    st.stop()

uploaded = st.file_uploader("Upload a traffic-sign image", type=["png", "jpg", "jpeg"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    preprocess = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
        confidence, predicted = probabilities.max(dim=0)
    st.success(f"Prediction: **{CLASS_NAMES[int(predicted)]}**")
    st.metric("Model confidence", f"{float(confidence)*100:.1f}%")
    top_values, top_indices = torch.topk(probabilities, 5)
    st.subheader("Top 5 predictions")
    st.bar_chart({
        CLASS_NAMES[int(i)]: float(v)
        for v, i in zip(top_values.cpu(), top_indices.cpu())
    })
    st.caption("Educational demonstration only. Always follow actual road signs and traffic rules.")
