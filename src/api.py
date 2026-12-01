
from contextlib import asynccontextmanager
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from experiments.chat_with_mentor import WisdomMentorApplication


# ---------------------------------------------------------
# APPLICATION STATE
# ---------------------------------------------------------

mentor = None

# Each browser conversation gets its own history.
session_histories = {}

# Protect shared model instances and session history.
request_lock = Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mentor

    print("Starting Wisdom Mentor API...")

    try:
        mentor = WisdomMentorApplication()
        print("Wisdom Mentor API is ready.")
        yield
    finally:
        mentor = None
        print("Wisdom Mentor API stopped.")


app = FastAPI(
    title="Wisdom-Grounded AI Mentor API",
    description="API for the Wisdom-Grounded AI Mentor project.",
    version="1.0.0",
    lifespan=lifespan
)


# ---------------------------------------------------------
# CORS CONFIGURATION
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ---------------------------------------------------------
# REQUEST AND RESPONSE MODELS
# ---------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    response: str
    wisdom_relevant: bool
    principles: list[dict]


# ---------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------

@app.get("/")
def home():
    return {
        "status": "running",
        "message": "Wisdom-Grounded AI Mentor API is active."
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if mentor is not None else "starting"
    }


# ---------------------------------------------------------
# CHAT ENDPOINT
# ---------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    global mentor

    if mentor is None:
        raise HTTPException(
            status_code=503,
            detail="Wisdom Mentor is still initializing."
        )

    query = request.message.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    session_id = request.session_id or str(uuid4())

    with request_lock:

        # Preserve the application's previous history.
        previous_app_history = mentor.conversation_history

        # Restore this user's own conversation.
        user_history = list(
            session_histories.get(session_id, [])
        )

        mentor.conversation_history = user_history

        # Capture the actual synthesis result without calling
        # the synthesizer a second time.
        captured_synthesis = {}
        original_synthesize = mentor.synthesizer.synthesize

        def capture_synthesis(*args, **kwargs):

            result = original_synthesize(*args, **kwargs)

            captured_synthesis["result"] = result

            return result

        mentor.synthesizer.synthesize = capture_synthesis

        try:

            response = mentor.respond(query)

            # Save this session's updated conversation.
            session_histories[session_id] = list(
                mentor.conversation_history
            )

            synthesis = captured_synthesis.get("result") or {}

            principles = synthesis.get("principles") or []

            return ChatResponse(
                session_id=session_id,
                response=response,
                wisdom_relevant=bool(
                    synthesis.get("wisdom_relevant", False)
                ),
                principles=principles
            )

        except Exception as exc:

            print(
                f"[API ERROR] {type(exc).__name__}: {exc}",
                flush=True
            )

            raise HTTPException(
                status_code=500,
                detail="Unable to process your message. Please try again."
            )

        finally:

            # Restore the original method and application history.
            mentor.synthesizer.synthesize = original_synthesize
            mentor.conversation_history = previous_app_history
