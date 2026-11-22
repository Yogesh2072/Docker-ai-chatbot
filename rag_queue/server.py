# here uuid is used to generate a unique identifier for each conversation thread.
# This allows the chatbot to maintain context across multiple messages in the same conversation.
# If a user does not provide a thread_id, a new one is generated, ensuring that each conversation is distinct and can be tracked separately.
import logging
import uuid

from dotenv import load_dotenv

from chatbot_main.rag_graph import run_chatbot
load_dotenv()

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError
from rq.job import JobStatus
from .client.rq_client import queue
from .queues.worker import process_query


logger = logging.getLogger(__name__)

app = FastAPI()


# Safety net: any exception an endpoint doesn't handle itself ends up here.
# The full traceback goes to the server log; the client gets a generic 500
# instead of internal details (file paths, connection strings, etc.).
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def enqueue_job(func, *args):
    """Put a job on the Redis queue, turning Redis outages into a clear 503."""
    try:
        return queue.enqueue(func, *args)
    except RedisError:
        logger.exception("Could not enqueue job: Redis unavailable")
        raise HTTPException(status_code=503, detail="Job queue is unavailable. Is Redis (valkey) running?")


def require_text(value: str, name: str) -> str:
    """Reject empty or whitespace-only input with a 400."""
    value = value.strip()
    if not value:
        raise HTTPException(status_code=400, detail=f"'{name}' must not be empty")
    return value


@app.get('/')
def root():
    return {"status": 'Server is up and running'}

@app.post('/chat')
def chat(
        query: str = Query(..., description="The chat query of user")
):
    query = require_text(query, "query")
    # here we are enqueueing the process_query function with the user's query as an argument.
    # This means that when a user sends a chat query, it will be processed asynchronously by a worker in the background,
    #  allowing the server to handle other requests without waiting for the processing to complete.
    job = enqueue_job(process_query, query)

    return { "status": "queued", "job_id": job.id }

@app.get('/job-status')
def get_result(
        job_id: str = Query(..., description="Job ID")
):
    try:
        job = queue.fetch_job(job_id=job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found (unknown ID or result expired)")

        status = job.get_status()
        print(f"Job {job_id} status: {status}")

        if status == JobStatus.FINISHED:
            return { "status": status, "result": job.return_value() }

        if status == JobStatus.FAILED:
            # Log the worker's traceback, but only tell the client that it failed
            latest = job.latest_result()
            logger.error("Job %s failed:\n%s", job_id, latest.exc_string if latest else "no traceback")
            return { "status": status, "result": None, "error": "The job failed while processing. Check the worker logs." }

        # queued / started / deferred / scheduled / stopped / canceled: no result yet
        return { "status": status, "result": None }

    except RedisError:
        logger.exception("Could not fetch job %s: Redis unavailable", job_id)
        raise HTTPException(status_code=503, detail="Job queue is unavailable. Is Redis (valkey) running?")

@app.get('/run-chatbot')
async def run_chatbot_endpoint(
        user_input: str = Query(..., description="The chat query of user"),
        thread_id: str | None = Query(None, description="Conversation ID. Omit to start a new conversation; pass the returned value to continue it."),
):
    user_input = require_text(user_input, "user_input")
    # No thread_id -> start a new conversation with a fresh ID.
    # The client sends this ID back on follow-up messages to continue the same conversation.
    # uuid means universally unique identifier, which is a 128-bit number used to identify information in computer systems.
    thread_id = (thread_id or "").strip() or str(uuid.uuid4())
    job = enqueue_job(run_chatbot, user_input, thread_id)
    return { "status": "queued", "job_id": job.id, "thread_id": thread_id }
