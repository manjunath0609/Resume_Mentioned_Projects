
"""
Vercel AI Gateway Service

Handles communication with AI models through
Vercel AI Gateway.
"""

import os
from openai import OpenAI

from config import (
    AI_GATEWAY_API_KEY,
    AI_GATEWAY_MODEL,
)

# ============================================================
# Vercel AI Gateway Client
# ============================================================

client = OpenAI(
    api_key=AI_GATEWAY_API_KEY,
    base_url="https://ai-gateway.vercel.sh/v1"
)

# ============================================================
# Generate Response
# ============================================================

def generate_response(prompt: str) -> str:

    response = client.chat.completions.create(
        model=AI_GATEWAY_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content or ""
