
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import hashlib
from PIL import Image

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RustBust",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "surface_defect_cnn.keras"
    )

    with open("class_names.json", "r") as file:
        class_names = json.load(file)

    return model, class_names


model, class_names = load_model()


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* COLOUR PALETTE
   Background: Charcoal
   Accent: Antique Gold / Brass
   Secondary: Teal
*/

.stApp {
    background:
        radial-gradient(
            ellipse at 50% 45%,
            rgba(20, 75, 68, 0.35),
            transparent 60%
        ),
        linear-gradient(
            145deg,
            #080D0F,
            #101A1A 55%,
            #080D0F
        );

    color: #EAF2ED;
}


/* MAIN PAGE CONTAINER */

.stMainBlockContainer {

    max-width: 680px;

    min-height: 100vh;

    margin-left: auto;
    margin-right: auto;

    padding: 2rem 1.5rem !important;

    display: flex;
    flex-direction: column;
    justify-content: center;
}


/* PROJECT TITLE */

h1 {

    color: #EDF5EF !important;

    text-align: center;

    font-size: clamp(2.5rem, 7vw, 3.7rem) !important;

    font-weight: 800 !important;

    letter-spacing: -2px;

    margin-bottom: 0.4rem !important;
}


/* TAGLINE */

.tagline {

    text-align: center;

    color: #B7C9C0;

    font-size: clamp(0.85rem, 3vw, 1.05rem);

    margin-bottom: 2.5rem;

    line-height: 1.6;
}

.tagline span {

    color: #C49A43;

    font-weight: 700;
}


/* UPLOAD AND CAMERA CONTAINERS */

[data-testid="stFileUploader"],
[data-testid="stCameraInput"] {

    width: 100%;

    box-sizing: border-box;

    background: rgba(255, 255, 255, 0.035);

    border: 1px solid rgba(113, 207, 185, 0.4);

    border-radius: 18px;

    padding: 1rem;

    transition: 0.25s ease;
}


/* HOVER EFFECT */

[data-testid="stFileUploader"]:hover,
[data-testid="stCameraInput"]:hover {

    border-color: #79CDBB;

    box-shadow:
        0 0 22px rgba(83, 207, 180, 0.10);
}


/* UPLOAD DROPZONE */

[data-testid="stFileUploaderDropzone"] {

    background: rgba(10, 23, 23, 0.8);

    border: 1px dashed rgba(139, 197, 178, 0.45);

    border-radius: 13px;
}


/* UPLOAD TEXT */

[data-testid="stFileUploaderDropzone"] * {

    color: #E4EEE8 !important;
}


/* UPLOAD AND CAMERA BUTTONS */

[data-testid="stFileUploaderDropzone"] button,
[data-testid="stCameraInput"] button {

    background: #C49A43 !important;

    color: #111510 !important;

    border: 1px solid #D5B45F !important;

    border-radius: 9px !important;

    font-weight: 700 !important;
}

[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stCameraInput"] button:hover {

    background: #D5B45F !important;

    color: #111510 !important;
}


/* PREDICT BUTTON SPACING */

.stButton {

    margin-top: 1.2rem;

    width: 100%;
}


/* PREDICT BUTTON */

.stButton > button {

    width: 100%;

    min-height: 3.7rem;

    background: linear-gradient(
        110deg,
        #A9822D,
        #C49A43
    );

    color: #111510;

    border: 1px solid #D5B45F;

    border-radius: 13px;

    font-size: 15px;

    font-weight: 800;

    letter-spacing: 2px;

    box-shadow:
        0 5px 22px rgba(196, 154, 67, 0.18);

    transition: all 0.25s ease;
}


/* BUTTON HOVER */

.stButton > button:hover {

    background: #D5B45F;

    color: #111510;

    border-color: #E0C477;

    transform: translateY(-2px);

    box-shadow:
        0 8px 28px rgba(196, 154, 67, 0.25);
}


/* PREDICTION RESULT CARD */

.result-card {

    width: 100%;

    box-sizing: border-box;

    margin-top: 1.5rem;

    padding: 2rem 1rem;

    text-align: center;

    border-radius: 20px;

    border: 1px solid rgba(113, 207, 185, 0.5);

    background: rgba(17, 39, 36, 0.82);

    box-shadow:
        0 0 30px rgba(54, 170, 147, 0.10);

    animation: appear 0.4s ease;
}


/* RESULT LABEL */

.result-label {

    color: #A2C5B8;

    font-size: 11px;

    letter-spacing: 3px;

    font-weight: 600;
}


/* PREDICTED CLASS */

.result-name {

    color: #F0F5EE;

    font-size: clamp(1.6rem, 6vw, 2.2rem);

    font-weight: 750;

    margin-top: 13px;
}


/* CONFIDENCE */

.result-confidence {

    color: #D5B45F;

    font-size: 14px;

    margin-top: 10px;
}


/* RESULT ANIMATION */

@keyframes appear {

    from {
        opacity: 0;
        transform: translateY(12px);
    }

    to {
        opacity: 1;
        transform: translateY(0);
    }
}


/* HIDE STREAMLIT BRANDING */

#MainMenu,
footer,
header {

    visibility: hidden;
}


/* TABLET AND PHONE RESPONSIVENESS */

@media (max-width: 600px) {

    .stMainBlockContainer {

        min-height: 100svh;

        padding: 1.5rem 1rem !important;

        justify-content: center;
    }

    h1 {

        font-size: 2.8rem !important;

        letter-spacing: -1.5px;
    }

    .tagline {

        font-size: 0.9rem;

        margin-bottom: 1.8rem;
    }

    [data-testid="stFileUploader"],
    [data-testid="stCameraInput"] {

        padding: 0.65rem;

        border-radius: 15px;
    }

    .stButton > button {

        min-height: 3.4rem;

        font-size: 14px;
    }

    .result-card {

        padding: 1.5rem 0.8rem;
    }
}


/* SHORT SCREENS */

@media (max-height: 650px) {

    .stMainBlockContainer {

        justify-content: flex-start;

        min-height: auto;
    }
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PROJECT TITLE AND TAGLINE
# --------------------------------------------------

st.title("RustBust")

st.markdown("""
<div class="tagline">
    Yo, your steel got issues?
    <span>Let's bust 'em.</span>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload photo",
    type=["jpg", "jpeg", "png", "bmp"]
)


# --------------------------------------------------
# CAMERA INPUT
# --------------------------------------------------

camera_photo = st.camera_input(
    "Take photo"
)


# --------------------------------------------------
# SELECT IMAGE
# --------------------------------------------------

selected_image = (
    camera_photo
    if camera_photo is not None
    else uploaded_file
)


# --------------------------------------------------
# RESET RESULT WHEN IMAGE CHANGES
# --------------------------------------------------

if selected_image is not None:

    image_bytes = selected_image.getvalue()

    image_signature = hashlib.md5(
        image_bytes
    ).hexdigest()

    if st.session_state.get("image_signature") != image_signature:

        st.session_state.pop("result", None)

        st.session_state["image_signature"] = image_signature

else:

    st.session_state.pop("result", None)

    st.session_state.pop("image_signature", None)


# --------------------------------------------------
# CNN PREDICTION
# --------------------------------------------------

if st.button(
    "PREDICT DEFECT",
    use_container_width=True
):

    if selected_image is None:

        st.warning(
            "Please upload a photo or take one using your camera."
        )

    else:

        # Read image
        image = Image.open(selected_image).convert("RGB")

        # Resize image
        image = image.resize((200, 200))

        # Normalize pixel values
        image_array = np.array(
            image
        ).astype("float32") / 255.0

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # Generate prediction
        predictions = model.predict(
            image_array,
            verbose=0
        )

        # Find predicted class
        predicted_index = int(
            np.argmax(predictions[0])
        )

        predicted_class = class_names[
            predicted_index
        ].replace("_", " ")

        confidence = float(
            predictions[0][predicted_index]
        ) * 100

        # Store result
        st.session_state["result"] = {
            "name": predicted_class,
            "confidence": confidence
        }


# --------------------------------------------------
# DISPLAY PREDICTION RESULT
# --------------------------------------------------

if "result" in st.session_state:

    result = st.session_state["result"]

    st.markdown(f"""
    <div class="result-card">

        <div class="result-label">
            PREDICTION RESULT
        </div>

        <div class="result-name">
            {result['name']}
        </div>

        <div class="result-confidence">
            Confidence · {result['confidence']:.2f}%
        </div>

    </div>
    """, unsafe_allow_html=True)
