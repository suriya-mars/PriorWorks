# Team Memory CLI + MCP server (Postgres and Langfuse support included).
#   docker run --rm team-memory --help
#   docker run --rm -e LANGFUSE_BASE_URL=... -e LANGFUSE_PUBLIC_KEY=... -e LANGFUSE_SECRET_KEY=... team-memory obs-purge
#   docker run --rm -i --entrypoint team-memory-mcp -e TEAM_MEMORY_DB=postgresql://... -e TEAM_MEMORY_DEVELOPER=... team-memory
FROM python:3.14-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --disable-pip-version-check ".[llm,pg,obs]" \
    && useradd --create-home --uid 10001 app
USER app
WORKDIR /home/app
ENTRYPOINT ["team-memory"]
