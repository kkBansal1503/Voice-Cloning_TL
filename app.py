import os
import sys
import importlib
import streamlit as st

sys.path.insert(0, "scripts")
pipeline = importlib.import_module("04_pipeline")

st.title("Voice Cloning (XTTS-v2)")
st.caption("Educational, non-commercial use. Only clone your own voice or a voice you have permission to use.")

options = {
    "My voice": "samples/my_voice.wav",
    "CMU ARCTIC slt (female)": "samples/ref_slt.wav",
    "CMU ARCTIC bdl (male)": "samples/ref_bdl.wav",
}
available = {name: path for name, path in options.items() if os.path.exists(path)}
choices = list(available.keys()) + ["Upload my own clip"]

choice = st.selectbox("Reference voice", choices)

ref_path = None
if choice == "Upload my own clip":
    uploaded = st.file_uploader("Upload a 10-15 s WAV clip", type=["wav"])
    if uploaded is not None:
        ref_path = "samples/_upload.wav"
        with open(ref_path, "wb") as f:
            f.write(uploaded.getbuffer())
else:
    ref_path = available[choice]

text = st.text_area("Text to speak", "Hello, this is my cloned voice. This is a short test.")

if st.button("Generate voice"):
    if ref_path is None:
        st.warning("Please upload a reference clip first.")
    elif not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Generating... this can take a minute or two on CPU."):
            out = pipeline.clone_voice(ref_path, text, "outputs/app_result.wav")
        st.success("Done!")
        st.audio(out)           