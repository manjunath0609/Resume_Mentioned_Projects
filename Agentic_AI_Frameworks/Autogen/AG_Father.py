
import asyncio
import os
import streamlit as st

from pathlib import Path
from dotenv import load_dotenv
from typing import AsyncGenerator, Any

# AutoGen 0.4+ Imports
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="AutoGen Morning Plan - NVIDIA NIM",
    page_icon="🌅",
    layout="wide"
)

st.title("🌅 AutoGen Multi-Agent Morning Coordinator")
st.caption("Created by PRAKASH SENAPATI")
st.caption("Powered by NVIDIA NIM + DeepSeek V4 Flash + AutoGen 0.4+")


# ==========================================
# 2. Environment Setup
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

nvidia_key = os.getenv("NVIDIA_API_KEY", "")

st.sidebar.header("Configuration")

api_key = st.sidebar.text_input(
    "NVIDIA API Key",
    value=nvidia_key,
    type="password"
)

MODEL_NAME = "deepseek-ai/deepseek-v4-flash"

BASE_URL = "https://integrate.api.nvidia.com/v1"


# ==========================================
# 3. Task Definition
# ==========================================

task_description = """
It is 7:30 AM at home.

Father has three responsibilities:

1. Kid 1 needs to go to School A.
   Arrival deadline: 8:00 AM.

2. Kid 2 needs to go to School B.
   Arrival deadline: 8:15 AM.

3. Father needs to go to Office.
   Arrival deadline: 9:00 AM.

Create a coordinated plan ensuring all deadlines are met.

Instructions:
- Coordinate all three responsibilities.
- Consider the order of travel.
- Avoid overlapping responsibilities.
- Clearly state departure and arrival times.
- Identify any missing travel information.
- Do not claim that all deadlines are feasible
  unless the required assumptions are satisfied.
"""

st.info(f"**Task:** {task_description}")


# ==========================================
# 4. Core AutoGen Logic
# ==========================================

async def get_team_stream(
    task: str,
    key: str
) -> AsyncGenerator[Any, None]:

    # Initialize NVIDIA NIM Model Client

    model_client = OpenAIChatCompletionClient(

        model=MODEL_NAME,

        api_key=key,

        base_url=BASE_URL,

        model_info={
            "vision": False,
            "function_calling": False,
            "json_output": False,
            "family": "unknown",
            "structured_output": False
        },

        temperature=0.3,

        max_tokens=2048,

        timeout=120,

        max_retries=2
    )

    try:

        # --------------------------------------
        # Agent 1: School A Coordinator
        # --------------------------------------

        agent1 = AssistantAgent(

            name="School_Agent_1",

            model_client=model_client,

            system_message="""
            You are School Agent 1.

            Responsibility:
            Take Kid 1 to School A.

            Deadline:
            Arrive before 8:00 AM.

            Tasks:
            1. Create a realistic schedule.
            2. Calculate departure time based on travel assumptions.
            3. Report the estimated arrival time.
            4. Identify any scheduling conflicts.

            Do not handle Kid 2 or Father's office.

            Share your plan with the other agents.
            """
        )


        # --------------------------------------
        # Agent 2: School B Coordinator
        # --------------------------------------

        agent2 = AssistantAgent(

            name="School_Agent_2",

            model_client=model_client,

            system_message="""
            You are School Agent 2.

            Responsibility:
            Take Kid 2 to School B.

            Deadline:
            Arrive before 8:15 AM.

            Tasks:
            1. Create a realistic schedule.
            2. Calculate departure time based on travel assumptions.
            3. Report the estimated arrival time.
            4. Identify scheduling conflicts with School Agent 1.

            Do not handle Kid 1 or Father's office.

            Share your plan with the other agents.
            """
        )


        # --------------------------------------
        # Agent 3: Office Coordinator
        # --------------------------------------

        agent3 = AssistantAgent(

            name="Office_Agent",

            model_client=model_client,

            system_message="""
            You are the Chief Scheduling Coordinator.

            Responsibility:
            Coordinate all three responsibilities.

            Father must reach the office by 9:00 AM.

            Tasks:

            1. Read the plans from School Agent 1 and School Agent 2.
            2. Check all departure and arrival times.
            3. Identify overlapping responsibilities.
            4. Verify whether one father can realistically
               complete all three responsibilities.
            5. Identify missing information such as
               travel distances and transport arrangements.
            6. Suggest alternatives if the schedule is impossible.

            Provide the final coordinated schedule.

            If all deadlines are feasible under clearly stated
            assumptions, conclude with exactly:

            ALL TASKS COMPLETED TERMINATE

            If they are not feasible, explain the conflicts
            instead of claiming completion.
            """
        )


        # --------------------------------------
        # Termination Condition
        # --------------------------------------

        termination = TextMentionTermination(
            "ALL TASKS COMPLETED TERMINATE"
        )


        # --------------------------------------
        # Multi-Agent Team
        # --------------------------------------

        team = RoundRobinGroupChat(

            participants=[
                agent1,
                agent2,
                agent3
            ],

            termination_condition=termination,

            max_turns=6
        )


        # --------------------------------------
        # Stream Agent Messages
        # --------------------------------------

        async for message in team.run_stream(task=task):
            yield message

    finally:

        await model_client.close()


# ==========================================
# 5. Streamlit Chat History
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display Existing Messages

for msg in st.session_state.messages:

    with st.chat_message(msg["source"]):
        st.write(msg["content"])


# ==========================================
# 6. Start Multi-Agent Planning
# ==========================================

if st.sidebar.button(
    "🚀 Start Planning",
    type="primary"
):

    if not api_key:

        st.error("Please enter your NVIDIA API Key.")

    else:

        # Clear Previous Conversation

        st.session_state.messages = []

        async def run_workflow():

            with st.status(
                "🤖 NVIDIA Multi-Agent Planning in Progress...",
                expanded=True
            ) as status:

                try:

                    async for message in get_team_stream(
                        task_description,
                        api_key
                    ):

                        # Ignore final TaskResult object
                        if not hasattr(message, "source"):
                            continue

                        source = message.source

                        content = message.content

                        if not content:
                            continue

                        # Save Chat History

                        st.session_state.messages.append({

                            "source": source,

                            "content": content

                        })

                        # Display Agent Message

                        with st.chat_message(source):

                            st.write(content)

                    status.update(
                        label="✅ Planning Completed!",
                        state="complete",
                        expanded=False
                    )

                except Exception as e:

                    status.update(
                        label="❌ Planning Failed",
                        state="error",
                        expanded=True
                    )

                    st.error(f"Execution Error: {e}")


        # Execute Async Workflow

        asyncio.run(run_workflow())
