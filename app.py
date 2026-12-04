"""Small Streamlit demo for Furniture Vision."""
from pathlib import Path
import tempfile
import streamlit as st
from furniture_vision.inference import predict_image

st.set_page_config(page_title="Furniture Vision", page_icon="🪑", layout="wide")
st.title("Furniture Vision: YOLO26 + Colour Attributes")
st.caption("Detect furniture categories, then estimate dominant and secondary colours.")

weights = st.text_input("Model weights", "runs/furniture/yolo26n/weights/best.pt")
conf = st.slider("Detection confidence threshold", 0.05, 0.95, 0.25, 0.05)
uploaded = st.file_uploader("Upload a furniture/interior image", type=["jpg", "jpeg", "png"])

if uploaded:
    if not Path(weights).exists():
        st.error("Model weights not found. Train the model first and enter the best.pt path.")
    else:
        suffix = Path(uploaded.name).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            source = tmp.name
        with st.spinner("Detecting furniture and estimating colours..."):
            result = predict_image(weights, source, conf=conf)
        left, right = st.columns([1.2, 1])
        with left:
            st.image(result["annotated_image"], caption="Detected objects and dominant colours")
        with right:
            st.subheader("Detected attributes")
            if result["detections"]:
                st.dataframe(result["detections"], use_container_width=True)
                st.download_button("Download JSON", Path(result["json"]).read_bytes(),
                                   file_name="furniture_attributes.json")
                st.download_button("Download CSV", Path(result["csv"]).read_bytes(),
                                   file_name="furniture_attributes.csv")
            else:
                st.info("No objects detected. Try lowering the confidence threshold.")
