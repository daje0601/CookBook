# Claude Code Telegram Remote

Telegram 봇을 통해 원격 서버에서 실행 중인 Claude Code CLI와 대화할 수 있는 브릿지입니다.

## Architecture

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Telegram    │────▶│  Telegram Bot    │────▶│  Claude Code    │
│  (Phone/PC)  │◀────│  (Python)        │◀────│  CLI (Server)   │
└──────────────┘     └──────────────────┘     └─────────────────┘
                     Session Manager가
                     유저별 세션을 유지
```

**핵심 원리**: Claude Code CLI의 `--print` 모드와 `--resume` 플래그를 활용하여 매 메시지마다 CLI를 호출하되, 동일한 conversation session을 이어갑니다.

## Quick Start

### 1. Telegram Bot 생성

1. Telegram에서 [@BotFather](https://t.me/BotFather)에게 `/newbot` 메시지 전송
2. 봇 이름과 username 설정
3. 발급받은 **Bot Token** 저장

### 2. 본인 Telegram User ID 확인

Telegram에서 [@userinfobot](https://t.me/userinfobot)에게 아무 메시지를 보내면 User ID를 알려줍니다.

### 3. 환경 변수 설정

```bash
cp .env.example .env
```

`.env` 파일을 편집합니다:

```bash
TELEGRAM_BOT_TOKEN=your-bot-token-here
ALLOWED_USER_IDS=[your-user-id]
ANTHROPIC_API_KEY=your-anthropic-api-key
CLAUDE_WORKING_DIR=/path/to/your/project
```

### 4-A. 직접 실행 (Python)

```bash
# 의존성 설치
pip install -r requirements.txt

# Claude Code CLI가 설치되어 있어야 합니다
# npm install -g @anthropic-ai/claude-code

# 환경 변수 로드 후 실행
export $(cat .env | xargs)
python bot.py
```

### 4-B. Docker로 실행

```bash
# .env 파일에 ANTHROPIC_API_KEY도 추가한 후:
docker compose up -d
```

## Usage

Telegram에서 봇에게 메시지를 보내면 됩니다:

| Command   | Description              |
|-----------|--------------------------|
| `/start`  | 봇 소개 및 명령어 안내   |
| `/new`    | 새 대화 시작 (세션 리셋) |
| `/status` | 현재 세션 상태 확인      |
| `/stop`   | 현재 세션 종료           |

일반 텍스트 메시지를 보내면 Claude Code에 전달되고, 응답이 돌아옵니다.

### Example

```
You: 현재 디렉토리의 파일 목록을 보여줘
Bot: [Claude Code가 ls 실행 결과를 반환]

You: main.py 파일의 버그를 찾아줘
Bot: [Claude Code가 파일을 읽고 분석한 결과를 반환]

You: 그 버그를 수정해줘
Bot: [이전 대화 맥락을 유지하며 수정 실행]
```

## How It Works

1. **Telegram 메시지 수신** → Bot이 메시지를 받음
2. **세션 확인** → 유저별 Claude Code 세션이 있는지 확인
3. **CLI 호출** → `claude --print --resume <session_id> --prompt "메시지"` 실행
4. **응답 파싱** → JSON 출력에서 텍스트 추출 + session_id 저장
5. **Telegram 응답** → 파싱된 텍스트를 유저에게 전송

`--resume` 플래그 덕분에 매 호출마다 이전 대화 맥락이 유지됩니다.

## Security

- `ALLOWED_USER_IDS`를 반드시 설정하여 허용된 사용자만 접근하도록 하세요
- Claude Code는 서버에서 실제 코드를 실행할 수 있으므로 신뢰할 수 있는 사용자만 허용해야 합니다
- `.env` 파일을 git에 커밋하지 마세요

## Configuration

| Environment Variable  | Required | Default  | Description                      |
|-----------------------|----------|----------|----------------------------------|
| `TELEGRAM_BOT_TOKEN`  | Yes      | -        | Telegram Bot API token           |
| `ANTHROPIC_API_KEY`   | Yes      | -        | Anthropic API key                |
| `ALLOWED_USER_IDS`    | No       | `[]`     | JSON array of allowed user IDs   |
| `CLAUDE_WORKING_DIR`  | No       | `cwd`    | Working directory for Claude     |
| `CLAUDE_BIN`          | No       | `claude` | Path to Claude Code binary       |
| `SESSION_TIMEOUT`     | No       | `3600`   | Session timeout in seconds       |
