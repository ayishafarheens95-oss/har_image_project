# pyrefly: ignore[missing-import]
import streamlit as st
# pyrefly: ignore[missing-import]
import numpy as np, pandas as pd, joblib, os
# pyrefly: ignore[missing-import]
import torch
# pyrefly: ignore[missing-import]
from torchvision import models, transforms
# pyrefly: ignore[missing-import]
from PIL import Image

st.set_page_config(page_title="Human Activity Recognition from Images", page_icon="🏃")

@st.cache_resource
def load_all():
    clf = joblib.load("model/har_image_classifier.pkl")
    meta = joblib.load("model/meta.pkl")
    net = models.mobilenet_v2(weights=None)
    net.load_state_dict(torch.load("model/mobilenet_v2_features.pth", map_location="cpu"))
    net.eval()
    return clf, meta, net

clf, meta, net = load_all()
CLASSES = meta["class_names"]
tfm = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                          transforms.Normalize(meta["mean"], meta["std"])])

def predict(img):
    x = tfm(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        f = net.features(x)
        f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1).numpy()
    pred = CLASSES[int(clf.predict(f)[0])]
    proba = clf.predict_proba(f)[0] if hasattr(clf, "predict_proba") else None
    return pred, proba

def show_result(img, true_label=None):
    st.image(img, use_container_width=True)
    pred, proba = predict(img)
    st.metric("Predicted activity", pred.replace("_", " ").title())
    if true_label is not None:
        if pred == true_label:
            st.success(f"Correct. The labelled activity is {true_label.replace('_', ' ')}.")
        else:
            st.error(f"Wrong this time. The labelled activity is {true_label.replace('_', ' ')}.")
    if proba is not None:
        if proba.max() < 0.40:
            st.warning("The model is not confident. This photo may not show one of the 15 activities clearly.")
        st.subheader("Top 3 predictions")
        for i in np.argsort(proba)[::-1][:3]:
            st.write(f"{CLASSES[i].replace('_', ' ').title()}: {proba[i]*100:.1f}%")
        st.subheader("Probability for each activity")
        st.bar_chart(pd.DataFrame({"Probability": proba}, index=CLASSES))

st.title("🏃 Human Activity Recognition from Images")
st.write("Upload a photo of a person and the model predicts which of 15 activities they are doing: "
         + ", ".join(c.replace("_", " ") for c in CLASSES) + ".")
st.caption(f"Model: {meta['model_name']} on MobileNetV2 features | "
           f"Test accuracy: {meta['test_accuracy']*100:.1f}% | Macro F1: {meta['macro_f1']:.3f}")

mode = st.radio("Choose input method", ["Upload an image", "Try a sample image"], horizontal=True)

if mode == "Upload an image":
    up = st.file_uploader("Choose a photo (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if up is not None:
        show_result(Image.open(up))
else:
    files_ = sorted(os.listdir("model/sample_images"))
    pick = st.selectbox("Sample image", files_)
    show_result(Image.open(f"model/sample_images/{pick}"), true_label=pick.rsplit("_", 1)[0])

st.caption("Educational project using a public image dataset. Predictions can be wrong.")