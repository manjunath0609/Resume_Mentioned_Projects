
import time
import os
import random
from pathlib import Path

from dotenv import load_dotenv
from phi.agent import Agent
from phi.model.openai import OpenAIChat
from phi.tools.yfinance import YFinanceTools


# -------------------------------------------------
# STEP 1: Load Environment Variables
# -------------------------------------------------

print("Loading environment variables...")

# Your .env file is inside the myenv folder
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH, override=True)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    raise ValueError(f"OPENROUTER_API_KEY not found in {ENV_PATH}")

print("OpenRouter API key loaded successfully!\n")


# -------------------------------------------------
# STEP 2: Configure OpenRouter Model
# -------------------------------------------------

def get_model():
    return OpenAIChat(
        id="openrouter/free",
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        max_tokens=2048
    )


print("OpenRouter model configured!\n")


# -------------------------------------------------
# STEP 3: Define Company Symbol Lookup
# -------------------------------------------------

def lookup_company_symbol(company: str) -> str:

    symbols = {
        "infosys": "INFY",
        "tesla": "TSLA",
        "apple": "AAPL",
        "microsoft": "MSFT",
        "amazon": "AMZN",
        "google": "GOOGL"
    }

    print(f"Looking up symbol for: {company}")

    result = symbols.get(company.strip().lower(), "Unknown")

    print(f"Found symbol: {result}\n")

    return result


# -------------------------------------------------
# STEP 4: Create Stock Data Agent
# -------------------------------------------------

print("Creating Stock Agent...")

stock_agent = Agent(
    name="Stock Agent",
    model=get_model(),
    tools=[
        YFinanceTools(
            stock_price=True,
            analyst_recommendations=True,
            stock_fundamentals=True
        )
    ],
    instructions=[
        "Fetch stock prices, company fundamentals, "
        "and analyst recommendations.",
        "Present the results in a clear summary table."
    ],
    markdown=True,
    show_tool_calls=True
)

print("Stock Agent Ready!\n")


# -------------------------------------------------
# STEP 5: Create Company Lookup Agent
# -------------------------------------------------

print("Creating Company Lookup Agent...")

company_lookup_agent = Agent(
    name="Company Lookup Agent",
    model=get_model(),
    tools=[lookup_company_symbol],
    instructions=[
        "Find stock symbols for companies based on their names.",
        "Return the company name and its stock ticker."
    ],
    markdown=True
)

print("Company Lookup Agent Ready!\n")


# -------------------------------------------------
# STEP 6: Create Finance Team Agent
# -------------------------------------------------

print("Creating Finance Team Agent...")

finance_team = Agent(
    name="Finance Team",
    model=get_model(),
    team=[stock_agent, company_lookup_agent],
    instructions=[
        "Coordinate the Stock Agent and Company Lookup Agent.",
        "Find company ticker symbols.",
        "Fetch stock prices, fundamentals, and analyst recommendations.",
        "Compare the requested companies.",
        "Present the final answer in a summary table."
    ],
    markdown=True,
    show_tool_calls=True
)

print("Finance Team Ready!\n")


# -------------------------------------------------
# STEP 7: Retry Logic
# -------------------------------------------------

def run_with_retry(agent, query, retries=3, delay=10):

    print("Running query with retry mechanism...\n")

    for attempt in range(1, retries + 1):

        print(f"Attempt {attempt} of {retries}")

        try:
            response = agent.run(query)

            if response:
                print("Response received successfully!\n")
                return response

            print("Empty response received.")

        except Exception as error:

            print(f"Attempt failed: {error}")

        if attempt < retries:

            wait_time = random.uniform(delay, delay + 5)

            print(
                f"Retrying in {wait_time:.2f} seconds...\n"
            )

            time.sleep(wait_time)

    print("Maximum retries reached.\n")

    return None


# -------------------------------------------------
# STEP 8: Run Finance Query
# -------------------------------------------------

query = "Compare stock data for Apple and Google."

print(f"Running Final Query: {query}\n")

response = run_with_retry(finance_team, query)


# -------------------------------------------------
# STEP 9: Display Results
# -------------------------------------------------

if response:

    print("\n========== FINAL OUTPUT ==========\n")
    print(response)

else:

    print("Failed to get a response after all retries.")
