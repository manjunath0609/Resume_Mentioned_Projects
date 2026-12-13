
import os
import base64
import requests
import streamlit as st

from io import BytesIO
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image

# --------------------------------------------------
# 1. Load Environment Variables
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

# --------------------------------------------------
# 2. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Multimodal NVIDIA NIM Analyzer",
    page_icon="🖼️",
    layout="centered"
)

st.title("🖼️ NVIDIA NIM Vision Analyzer")
st.caption(
    "Powered by Streamlit, NVIDIA NIM and Llama 3.2 Vision"
)

# --------------------------------------------------
# 3. NVIDIA API Key
# --------------------------------------------------

nvidia_key = os.getenv("NVIDIA_API_KEY")

if not nvidia_key:
    nvidia_key = st.sidebar.text_input(
        "NVIDIA API Key",
        type="password"
    )

if not nvidia_key:
    st.warning(
        "Please provide NVIDIA_API_KEY in your .env file "
        "or sidebar."
    )
    st.stop()

# --------------------------------------------------
# 4. Image Selection
# --------------------------------------------------

st.subheader("1. Choose an Image")

input_option = st.radio(
    "Image Source",
    ["Upload Image", "Use Sample Random Image"],
    horizontal=True
)

pil_image = None

if input_option == "Upload Image":

    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:
        pil_image = Image.open(uploaded_file).convert("RGB")

else:

    if st.button("Fetch New Sample Image"):

        try:
            response = requests.get(
                "https://picsum.photos/600/400",
                timeout=30
            )
            response.raise_for_status()

            st.session_state["sample_img"] = response.content

        except requests.RequestException as e:
            st.error(f"Image download failed: {e}")

    if "sample_img" not in st.session_state:

        try:
            response = requests.get(
                "https://picsum.photos/600/400",
                timeout=30
            )
            response.raise_for_status()

            st.session_state["sample_img"] = response.content

        except requests.RequestException as e:
            st.error(f"Image download failed: {e}")

    if "sample_img" in st.session_state:
        pil_image = Image.open(
            BytesIO(st.session_state["sample_img"])
        ).convert("RGB")

# --------------------------------------------------
# 5. Display Image
# --------------------------------------------------

if pil_image is not None:
    st.image(
        pil_image,
        caption="Image Preview",
        use_container_width=True
    )

# --------------------------------------------------
# 6. User Prompt
# --------------------------------------------------

st.subheader("2. Enter Prompt")

user_prompt = st.text_area(
    "What would you like to ask about this image?",
    value=(
        "Describe the content of this image in detail "
        "and list its key elements."
    ),
    height=120
)

# --------------------------------------------------
# 7. NVIDIA NIM Vision Function
# --------------------------------------------------

def run_nvidia_vision_analysis(
    image: Image.Image,
    prompt: str,
    api_key: str
):

    # Convert PIL Image into JPEG bytes
    image_buffer = BytesIO()

    image.save(
        image_buffer,
        format="JPEG",
        quality=90
    )

    image_bytes = image_buffer.getvalue()

    # Encode image into Base64
    image_base64 = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    image_data_url = (
        f"data:image/jpeg;base64,{image_base64}"
    )

    # NVIDIA NIM model-specific endpoint
    url = (
        "https://integrate.api.nvidia.com/v1/"
        "meta/llama-3.2-90b-vision-instruct"
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

    payload = {
        "model": "meta/llama-3.2-90b-vision-instruct",

        "messages": [
            {
                "role": "user",

                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url
                        }
                    }
                ]
            }
        ],

        "max_tokens": 1024,
        "temperature": 0.2,
        "top_p": 0.7,
        "stream": False
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=180
    )

    # Raise an exception for HTTP errors
    response.raise_for_status()

    result = response.json()

    return result["choices"][0]["message"]["content"]

# --------------------------------------------------
# 8. Trigger Image Analysis
# --------------------------------------------------

if st.button(
    "🚀 Analyze Image",
    type="primary",
    disabled=(pil_image is None)
):

    with st.spinner(
        "🤖 NVIDIA NIM is analyzing your image..."
    ):

        try:

            analysis_result = run_nvidia_vision_analysis(
                pil_image,
                user_prompt,
                nvidia_key
            )

            st.success("Analysis Complete!")

            st.markdown("### 📋 Analysis Result")

            st.markdown(analysis_result)

        except requests.exceptions.HTTPError as e:

            st.error(
                f"NVIDIA API HTTP Error: {e}"
            )

            if e.response is not None:
                st.code(e.response.text)

        except Exception as e:

            st.error(
                f"An error occurred: {e}"
            )
