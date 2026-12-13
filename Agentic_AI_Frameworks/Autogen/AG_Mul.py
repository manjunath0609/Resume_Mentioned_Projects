
import asyncio
import os
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv

# AutoGen 0.4+ Imports
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="Multi-Agent Team - NVIDIA NIM",
    page_icon="👥",
    layout="wide"
)

st.title("👥 Multi-Agent Collaboration Team (NVIDIA NIM)")
st.caption(
    "Business Analyst → Python Developer → Code Reviewer"
)

# ==========================================
# 2. Environment Setup
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

nvidia_key = os.getenv("NVIDIA_API_KEY", "")

# NVIDIA NIM Configuration
MODEL_NAME = "deepseek-ai/deepseek-v4-flash"

BASE_URL = "https://integrate.api.nvidia.com/v1"


# ==========================================
# 3. Sidebar API Key Check
# ==========================================

st.sidebar.header("NVIDIA Configuration")

api_key = st.sidebar.text_input(
    "NVIDIA API Key",
    value=nvidia_key,
    type="password"
)

st.sidebar.write(f"Model: {MODEL_NAME}")

if not api_key:
    st.warning(
        "Please provide NVIDIA_API_KEY in your .env file "
        "or sidebar."
    )
    st.stop()


# ==========================================
# 4. Input Task
# ==========================================

user_task = st.text_area(
    "Enter a software or business task:",
    value=(
        "Create a Python script to calculate monthly EMI "
        "for a loan and print a summary table."
    ),
    height=120
)


# ==========================================
# 5. Async Multi-Agent Core Function
# ==========================================

async def run_multi_agent_team(
    task: str,
    api_key: str
):

    # Initialize NVIDIA NIM Model Client

    model_client = OpenAIChatCompletionClient(

        model=MODEL_NAME,

        api_key=api_key,

        base_url=BASE_URL,

        model_info={
            "vision": False,
            "function_calling": False,
            "json_output": False,
            "family": "unknown",
            "structured_output": False
        },

        temperature=0.3,

        max_tokens=4096,

        timeout=180,

        max_retries=2
    )

    try:

        # --------------------------------------
        # Agent 1: Business Analyst
        # --------------------------------------

        analyst = AssistantAgent(

            name="Business_Analyst",

            model_client=model_client,

            system_message="""
            You are an experienced Business Analyst.

            Your responsibilities:

            1. Understand the user's requirements.
            2. Identify the main objective.
            3. Break the task into 3 clear technical requirements.
            4. Identify inputs, outputs and constraints.
            5. Explain expected functionality.

            Do not write the complete Python code.

            Present clear requirements for the developer.
            """
        )


        # --------------------------------------
        # Agent 2: Python Developer
        # --------------------------------------

        developer = AssistantAgent(

            name="Python_Developer",

            model_client=model_client,

            system_message="""
            You are a Senior Python Developer.

            Your responsibilities:

            1. Read the Business Analyst's requirements.
            2. Develop a complete Python solution.
            3. Follow Python best practices.
            4. Use meaningful variable names.
            5. Include appropriate error handling.
            6. Add comments where necessary.
            7. Provide example input and output.

            Produce executable Python code.

            Submit your implementation to the Code Reviewer.
            """
        )


        # --------------------------------------
        # Agent 3: Code Reviewer
        # --------------------------------------

        reviewer = AssistantAgent(

            name="Code_Reviewer",

            model_client=model_client,

            system_message="""
            You are an experienced Python Code Reviewer.

            Your responsibilities:

            1. Review the developer's Python code.
            2. Check logical correctness.
            3. Check syntax and runtime issues.
            4. Check edge cases.
            5. Check readability and maintainability.

            If the implementation is incorrect:
            - Clearly explain the problems.
            - Request corrections from the developer.

            If the implementation is acceptable:
            - Summarize your review.
            - State the final approval.
            - Include the exact word TERMINATE.

            Do not approve incomplete or incorrect code.
            """
        )


        # --------------------------------------
        # Termination Condition
        # --------------------------------------

        termination = TextMentionTermination(
            "TERMINATE"
        )


        # --------------------------------------
        # Multi-Agent Team
        # --------------------------------------

        team = RoundRobinGroupChat(

            participants=[
                analyst,
                developer,
                reviewer
            ],

            termination_condition=termination,

            max_turns=9
        )


        # --------------------------------------
        # Execute Team Conversation
        # --------------------------------------

        messages = []

        async for message in team.run_stream(task=task):

            # Exclude final TaskResult object
            if not hasattr(message, "source"):
                continue

            messages.append(message)

        return messages

    finally:

        await model_client.close()


# ==========================================
# 6. Trigger Team Execution
# ==========================================

if st.button(
    "🚀 Run NVIDIA Multi-Agent Team",
    type="primary"
):

    with st.spinner(
        "🤖 NVIDIA Multi-Agent Team is collaborating..."
    ):

        try:

            stream_messages = asyncio.run(
                run_multi_agent_team(
                    user_task,
                    api_key
                )
            )

            st.success("Team Collaboration Completed!")

            st.subheader("💬 Live Team Conversation Log")

            # Display Agent Messages

            for msg in stream_messages:

                with st.chat_message(msg.source):

                    st.write(
                        f"**Agent: {msg.source}**"
                    )

                    if isinstance(msg.content, str):
                        st.markdown(msg.content)
                    else:
                        st.write(msg.content)

        except Exception as e:

            st.error(
                f"Error executing multi-agent team: {e}"
            )
