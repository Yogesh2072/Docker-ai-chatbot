import os

from dotenv import load_dotenv
from rag_queue.server import app
# why serv
import uvicorn

load_dotenv()

# use 'export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES'
# and then run the below command to start the server
# python -m rag_queue.main to start the server on http://127.0.0.1:8001
#
# Inside Docker, API_HOST is set to 0.0.0.0 so the server is reachable from outside the container.

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "127.0.0.1"),
        port=int(os.getenv("API_PORT", "8001")),
    )
