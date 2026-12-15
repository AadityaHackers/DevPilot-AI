# # import os
# # from dotenv import load_dotenv
# # from google import genai

# # # Load environment variables
# # load_dotenv()

# # # Read API key
# # api_key = os.getenv("GEMINI_API_KEY")

# # if not api_key:
# #     raise ValueError("Gemini API key not found. Check your .env file.")

# # # Create Gemini client
# # client = genai.Client(api_key=api_key)

# # # Send prompt
# # response = client.models.generate_content(
# #     model="gemini-3.5-flash-lite",
# #     contents="Explain AI agents in simple words."
# # )

# # print(response.text)

# #---------------------------------------------------------------

# import os
# from dotenv import load_dotenv
# from google import genai
# from google.genai import types

# load_dotenv()

# api_key = os.getenv("GEMINI_API_KEY")

# if not api_key:
#     raise ValueError("Gemini API key not found.")

# client = genai.Client(api_key=api_key)

# # TOOL 1: Calculate token cost
# def calculate_cost(tokens: int) -> str:
#     """Calculate the estimated cost for a given number of tokens."""
#     if tokens < 0:
#         return "Token count cannot be negative."

#     cost_per_token = 0.002
#     total = tokens * cost_per_token

#     return f"Total cost: Rs. {total:.2f}"


# # TOOL 2: Analyze text
# def analyze_text(text: str) -> str:
#     """Count the words and characters in the supplied text."""
#     words = len(text.split())
#     characters = len(text)

#     return f"Words: {words}, Characters: {characters}"


# # TOOL 3: Count vowels
# def count_vowels(text: str) -> str:
#     """Count vowels in the supplied text."""
#     vowels = "aeiouAEIOU"
#     count = sum(1 for char in text if char in vowels)

#     return f"Vowel count: {count}"


# # Register tools with Gemini
# tools = [
#     calculate_cost,
#     analyze_text,
#     count_vowels
# ]

# # Ask Gemini to select and execute the appropriate tool #stateful, triggers sdk warning

# # response = client.models.generate_content(
# #     model="gemini-3.5-flash-lite",
# #     contents=(
# #         # "Use the count_vowels tool to count vowels "
# #         # "in the text: Artificial Intelligence"
# #         "Calculate the cost of 5000 tokens."
# #         "Analyze this text: Demandbase is building AI developer tools."
# #         "Count vowels in Cloud Engineering."
# #     ),
# #     config=types.GenerateContentConfig(
# #         tools=tools
# #     )
# # )
# #------------ #stateless chat.get_history(), Recommended by sdk, automate function call
# chat = client.chats.create(
#     model="gemini-3.5-flash-lite",
#     config=types.GenerateContentConfig(tools=tools)
# )

# response = chat.send_message(
#     "Calculate the cost of 5000 tokens."
# )

# print(response.text)

# print("Gemini Agent Response:")
# print(response.text)




# -----------------------
import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Gemini API key not found.")

client = genai.Client(api_key=api_key)

# Initialize the FastAPI app (this is what Uvicorn looks for)
app = FastAPI()

# Define the expected JSON input structure
class AgentRequest(BaseModel):
    prompt: str


# TOOL 1: Calculate token cost
def calculate_cost(tokens: int) -> str:
    """Calculate the estimated cost for a given number of tokens."""
    if tokens < 0:
        return "Token count cannot be negative."

    cost_per_token = 0.002
    total = tokens * cost_per_token

    return f"Total cost: Rs. {total:.2f}"


# TOOL 2: Analyze text
def analyze_text(text: str) -> str:
    """Count the words and characters in the supplied text."""
    words = len(text.split())
    characters = len(text)

    return f"Words: {words}, Characters: {characters}"


# TOOL 3: Count vowels
def count_vowels(text: str) -> str:
    """Count vowels in the supplied text."""
    vowels = "aeiouAEIOU"
    count = sum(1 for char in text if char in vowels)

    return f"Vowel count: {count}"


# Register tools with Gemini
tools = [
    calculate_cost,
    analyze_text,
    count_vowels
]


# Expose the agent as a POST endpoint
@app.post("/agent/run")
def run_agent(request: AgentRequest):
    # Create a fresh chat session per API request so user history doesn't mix
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(tools=tools)
    )
    
    response = chat.send_message(request.prompt)
    
    return {"response": response.text}