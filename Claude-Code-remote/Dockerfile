FROM python:3.12-slim

# Install Node.js (Claude Code CLI requires it)
RUN apt-get update && \
    apt-get install -y curl && \
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && \
    apt-get install -y nodejs && \
    rm -rf /var/lib/apt/lists/*

# Install Claude Code CLI
RUN npm install -g @anthropic-ai/claude-code

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Working directory for Claude Code sessions
RUN mkdir -p /workspace
ENV CLAUDE_WORKING_DIR=/workspace

CMD ["python", "bot.py"]
