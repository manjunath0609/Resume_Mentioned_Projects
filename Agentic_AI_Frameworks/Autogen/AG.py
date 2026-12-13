
import asyncio
import os
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

# AutoGen 0.4+ Imports
from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load .env from the project directory
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

# Page Config
st.set_page_config(
    page_title="Single Agent - NVIDIA NIM",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Single Agent (Non-Tech Mentor)")
st.caption("Powered by AutoGen 0.4+ and NVIDIA NIM")

# 1. API Key Check
nvidia_key = os.getenv("NVIDIA_API_KEY")

if not nvidia_key:
    nvidia_key = st.sidebar.text_input(
        "NVIDIA API Key",
        type="password"
    )

if not nvidia_key:
    st.warning(
        "⚠️ Please provide NVIDIA_API_KEY in your .env file or sidebar."
    )
    st.stop()

# 2. Input Prompt
user_prompt = st.text_area(
    "Ask a non-technical question:",
    value="Can you explain how a database index works using a library analogy?",
    height=100
)

# 3. Async Core Function
async def run_single_agent(prompt: str, api_key: str):

    model_client = OpenAIChatCompletionClient(
        model="nemotron-3-ultra-550b-a55b",
        api_key=api_key,
        base_url="https://integrate.api.nvidia.com/v1",
        model_info=ModelInfo(
            vision=False,
            function_calling=True,
            json_output=False,
            family="unknown",
            structured_output=False
        )
    )

    try:
        mentor = AssistantAgent(
            name="NonTech_Mentor",
            model_client=model_client,
            system_message=(
                "You are a friendly technical educator explaining "
                "concepts to a non-technical audience. "
                "Avoid code or heavy jargon. "
                "Use clear real-world analogies."
            ),
        )

        response = await mentor.run(task=prompt)

        # Return final agent response
        return response.messages[-1].content

    finally:
        await model_client.close()


# 4. Trigger Analysis
if st.button("🚀 Ask Mentor", type="primary"):

    with st.spinner("NVIDIA NIM is generating explanation..."):

        try:
            result = asyncio.run(
                run_single_agent(user_prompt, nvidia_key)
            )

            st.success("Response Generated!")
            st.markdown(result)

        except Exception as e:
            st.error(f"Error: {e}")
