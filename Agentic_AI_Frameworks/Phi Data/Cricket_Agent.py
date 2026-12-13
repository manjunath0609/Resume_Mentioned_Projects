
import streamlit as st
from phi.agent import Agent
from phi.model.openai import OpenAIChat
from phi.tools.duckduckgo import DuckDuckGo
from dotenv import load_dotenv
import os

# Load API key
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY not found in .env file!")

# Common OpenRouter model configuration
def get_model():
    return OpenAIChat(
        id="nvidia/nemotron-3.5-lightning:free",
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )

# Agent 1: Live Match
match_agent = Agent(
    name="Live Match Agent",
    model=get_model(),
    tools=[DuckDuckGo()],
    instructions=[
        "Search for live cricket match scores.",
        "Summarize the score, top players, and match situation.",
        "Use markdown tables for clarity."
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=True,
)

# Agent 2: Player Statistics
player_agent = Agent(
    name="Player Stats Agent",
    model=get_model(),
    tools=[DuckDuckGo()],
    instructions=[
        "Find recent player statistics.",
        "Include batting and bowling stats for the last 5 matches.",
        "Use tables for formatting."
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=True,
)

# Agent 3: Cricket News
news_agent = Agent(
    name="Cricket News Agent",
    model=get_model(),
    tools=[DuckDuckGo()],
    instructions=[
        "Find and summarize the latest cricket news.",
        "Highlight upcoming matches, injuries, and tournament updates.",
        "List headlines with sources."
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=True,
)

# Main Cricket Team
cricket_team = Agent(
    name="Cricket Analysis Team",
    model=get_model(),
    team=[match_agent, player_agent, news_agent],
    instructions=[
        "Provide live match scores, player statistics, and news updates.",
        "Delegate tasks to the appropriate specialist agents.",
        "Use structured formatting and markdown tables."
    ],
    show_tool_calls=True,
    markdown=True,
    debug_mode=True,
)

# Streamlit UI
st.set_page_config(
    page_title="Cricket AI",
    layout="wide"
)

st.title("🏏 Cricket AI - Live Scores, Player Stats & News")

# User input
col1, col2 = st.columns(2)

with col1:
    match_query = st.text_input(
        "Enter Match (e.g., India vs Australia):"
    )

with col2:
    player_query = st.text_input(
        "Enter Player (e.g., Virat Kohli):"
    )

# Fetch data
if st.button("Get Cricket Updates"):

    if not match_query and not player_query:
        st.warning("Please enter a match or player name.")

    else:
        query = "Get the latest cricket information."

        if match_query:
            query += f" Find the latest score of {match_query}."

        if player_query:
            query += f" Find recent statistics for {player_query}."

        query += " Also provide the latest cricket news."

        with st.spinner("Fetching cricket data..."):

            try:
                response = cricket_team.run(query)

                st.markdown(response.content)

            except Exception as e:
                st.error(f"Error: {e}")
