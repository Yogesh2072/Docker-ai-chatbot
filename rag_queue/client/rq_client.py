import os

from dotenv import load_dotenv
from redis import Redis
from rq import Queue

load_dotenv()

# Defaults to the local Redis/Valkey; docker-compose sets REDIS_URL=redis://valkey:6379
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")

queue = Queue(connection=Redis.from_url(REDIS_URL))
