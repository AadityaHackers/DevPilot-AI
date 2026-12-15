import os
import time
import logging
import uuid
import asyncio

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from google import genai
from google.genai import types, errors
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import asynccontextmanager

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Gemini API key not found.")

# client = genai.Client(api_key=api_key)
client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=10000,       #10,000 milliseconds = 10 seconds
        retry_options=types.HttpRetryOptions( #disable auto matic retries 
            attempts=1
        )
    )
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.info("DevPilot AI starting...")

    monitor_task = asyncio.create_task(monitor_gemini())

    yield

    monitor_task.cancel()

    try:
        await monitor_task
    except asyncio.CancelledError:
        logging.info("Gemini monitor stopped.")

    logging.info("DevPilot AI shutting down...")


app = FastAPI(
    title="DevPilot AI",
    version="1.0",
    lifespan=lifespan
)

@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        latency = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        response.headers["X-Request-ID"] = request_id

        logging.info(
            f"Request ID: {request_id} | "
            f"Path: {request.url.path} | "
            f"Status: {response.status_code} | "
            f"Latency: {latency} ms"
        )

        return response

    except Exception:
        logging.exception(
            f"Request failed | Request ID: {request_id}"
        )
        raise #rethrows the original exception instead of hiding it


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):

    request_id = getattr(request.state, "request_id", "unknown")

    logging.error(
        f"Unhandled error | Request ID: {request_id} | Error: {exc}",
        exc_info=True
    )

    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": "Internal server error",
            "request_id": request_id
        }
    )


# Request validation
class AgentRequest(BaseModel):
    prompt: str = Field(..., min_length=1)


# TOOL 1: Calculate token cost

def calculate_cost(tokens: int) -> str:
    """Calculate estimated token cost."""

    if not isinstance(tokens, int) or isinstance(tokens, bool):
        raise ValueError("Tokens must be an integer.")

    if tokens < 0:
        raise ValueError("Token count cannot be negative.")

    total = tokens * 0.002

    return f"Total cost: Rs. {total:.2f}"


# TOOL 2: Analyze text
def analyze_text(text: str) -> str:
    """Count words and characters."""
    words = len(text.split())
    characters = len(text)
    return f"Words: {words}, Characters: {characters}"


# TOOL 3: Count vowels
def count_vowels(text: str) -> str:
    """Count vowels in text."""
    vowels = "aeiouAEIOU"
    count = sum(1 for char in text if char in vowels)
    return f"Vowel count: {count}"


tools = [
    calculate_cost,
    analyze_text,
    count_vowels
]
#Multiple Tool Calling
MAX_TOOL_CALLS = 5

#temporarily storing previously retrieved data so that we can access it faster without repeating the same operation.
cache = {
    "gemini_status": None,
    "expires_at": 0
}

CACHE_TTL = 60

def get_cached_status():  #checks whether cached data is still valid.
    current_time = time.monotonic() #avoids problems caused by system clock changes.

    if current_time < cache["expires_at"]:
        return cache["gemini_status"]

    return None

def update_cache(status: bool):
    cache["gemini_status"] = status
    cache["expires_at"] = time.monotonic() + CACHE_TTL

async def monitor_gemini():
    while True:
        try:
            status = await asyncio.to_thread( #runs the synchronous SDK call in a worker thread so it doesn't block FastAPI's event loop.
                check_gemini_connection
            )

            update_cache(status)

            logging.info(
                f"Gemini status updated: "
                f"{'AVAILABLE' if status else 'UNAVAILABLE'}"
            )

        except Exception:
            update_cache(False)
            logging.exception("Gemini monitoring failed")

        await asyncio.sleep(30)


def check_gemini_connection():
    try:
        client.models.get(
            model="gemini-3.5-flash-lite"
        )
        return True

    except Exception:
        logging.exception("Gemini connectivity check failed")
        return False

@app.get("/")
def home():
    return {"message": "Welcome to DevPilot AI"}

@app.get("/health/live")         
def liveness():              #application runnning?,not require gemini availability,check stuck process
    return {                 
        "status": "alive",
        "service": "DevPilot AI"
    }

          #Readiness: application serves request, can check gemini api
@app.get("/health/ready")
def readiness():
    gemini_status = get_cached_status()

    if gemini_status is None:
        raise HTTPException(
            status_code=503,
            detail="Gemini availability status is unknown."
        )

    if not gemini_status:
        raise HTTPException(
            status_code=503,
            detail="Gemini service is unavailable."
        )

    return {
        "status": "ready",
        "service": "DevPilot AI",
        "gemini": "available"
    }

# @app.get("/test-error")
# def test_error():
#     raise ValueError("Simulated unexpected error")

# @app.get("/test-timeout")
# def test_timeout():
#     try:
#         raise FutureTimeoutError("Simulated timeout")

#     except FutureTimeoutError:
#         logging.exception("Simulated timeout occurred")

#         raise HTTPException(
#             status_code=504,
#             detail="Gemini request timed out. Please try again."
#         )

@app.post("/agent/run")
def run_agent(
    request: Request,           #Accesses FastAPI middleware state
    agent_request: AgentRequest #Contains the incoming JSON prompt
):

    request_id = request.state.request_id
    
    start_time = time.perf_counter()

    logging.info(f"Request started: {request_id}")

    try:
        logging.info("Agent request received")

        chat = client.chats.create(
            model="gemini-3.5-flash-lite",
            # config=types.GenerateContentConfig(tools=tools)
            
            config=types.GenerateContentConfig(
                tools=tools,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=MAX_TOOL_CALLS
                )
            )

        )

        response = chat.send_message(agent_request.prompt)

        usage = response.usage_metadata

        logging.info(
            f"Token usage | Input: {usage.prompt_token_count} | "
            f"Output: {usage.candidates_token_count} | "
            f"Total: {usage.total_token_count}"
        )

        token_usage = {
            "input_tokens": usage.prompt_token_count,
            "output_tokens": usage.candidates_token_count,
            "total_tokens": usage.total_token_count
        }
        latency = round(
            (time.perf_counter() - start_time) * 1000, 2
        )

        logging.info(
            f"Agent request completed: {request_id}"
        )

        return {
            "status": "success",
            "request_id": request_id,
            "prompt": agent_request.prompt,
            "response": response.text,
            "token_usage": token_usage,
            "latency_ms": latency
        }

#------------------1st--------------
    # except Exception:
    #     logging.exception(f"Request failed: {request_id}")

    #     raise HTTPException(
    #         status_code=502,
    #         detail="Agent execution failed. Please try again."
    #     )
    
#------------------2nd--------------
    # except errors.APIError as error:
    #     logging.exception(f"Gemini API error: {request_id}")

    #     raise HTTPException(
    #         status_code=502,
    #         detail="Gemini service is temporarily unavailable."
    #     )

    # except Exception:
    #     logging.exception(f"Unexpected error: {request_id}")

    #     raise HTTPException(
    #         status_code=500,
    #         detail="An unexpected error occurred."
    #     )

    except FutureTimeoutError:
        logging.exception(f"Request timed out: {request_id}")

        raise HTTPException(
            status_code=504,
            detail="Gemini request timed out. Please try again."
        )

    except errors.APIError:
        logging.exception(f"Gemini API error: {request_id}")

        raise HTTPException(
            status_code=502,
            detail="Gemini service is temporarily unavailable."
        )

    except Exception:
        logging.exception(f"Unexpected error: {request_id}")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred."
        )
