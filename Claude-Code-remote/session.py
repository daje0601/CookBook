"""
Claude Code Session Manager

Claude Code CLI를 subprocess로 실행하고,
세션(conversation)을 유지하며 메시지를 주고받는 모듈.

두 가지 모드를 지원합니다:
  1. --print 모드: 매 요청마다 새 프로세스를 생성하되, --resume으로 세션 이어가기
  2. SDK 모드(선택): Claude Code SDK의 subprocesses를 직접 활용
"""

import json
import logging
import os
import subprocess
import uuid

logger = logging.getLogger(__name__)

# Claude Code CLI binary (PATH에 있어야 함)
CLAUDE_BIN = os.environ.get("CLAUDE_BIN", "claude")

# Output format
OUTPUT_FORMAT = os.environ.get("CLAUDE_OUTPUT_FORMAT", "text")  # text or json


class ClaudeCodeSession:
    """
    각 사용자의 Claude Code 대화 세션을 관리합니다.

    --print 모드를 사용하여 매 메시지마다 CLI를 호출하고,
    --resume 플래그로 이전 대화를 이어갑니다.
    """

    def __init__(self, working_dir: str | None = None):
        self.working_dir = working_dir or os.getcwd()
        self.session_id: str | None = None
        self._alive = True

    def send_message(self, message: str) -> str:
        """
        Claude Code CLI에 메시지를 보내고 응답을 받습니다.

        첫 번째 호출: 새 세션을 시작하고 session_id를 기록
        이후 호출: --resume 플래그로 기존 세션을 이어감
        """
        if not self._alive:
            raise RuntimeError("Session has been terminated")

        cmd = [CLAUDE_BIN, "--print"]

        # 이전 세션이 있으면 이어서 대화
        if self.session_id:
            cmd.extend(["--resume", self.session_id])

        # JSON 출력 모드를 사용하면 session_id를 파싱할 수 있음
        cmd.extend(["--output-format", "json"])
        cmd.extend(["--verbose"])

        # 메시지를 stdin으로 전달
        cmd.extend(["--prompt", message])

        logger.info("Running: %s", " ".join(cmd[:6]) + " ...")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=self.working_dir,
                timeout=300,  # 5분 타임아웃
                env={**os.environ, "CLAUDE_CODE_ENTRYPOINT": "telegram-remote"},
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                "Claude Code took too long to respond (>5min). "
                "Try a simpler request or /new to reset."
            )

        if result.returncode != 0:
            stderr = result.stderr.strip()
            logger.error("Claude Code error (rc=%d): %s", result.returncode, stderr)
            raise RuntimeError(f"Claude Code exited with error:\n{stderr}")

        # JSON 출력에서 응답 텍스트와 session_id 추출
        raw_output = result.stdout.strip()
        response_text = self._parse_response(raw_output)

        return response_text

    def _parse_response(self, raw: str) -> str:
        """
        JSON 출력을 파싱하여 텍스트 응답을 추출하고,
        session_id를 저장합니다.
        """
        # claude --print --output-format json 의 출력을 파싱
        # 출력은 JSON 객체이거나 JSONL 형식일 수 있음
        try:
            data = json.loads(raw)
            return self._extract_from_json(data)
        except json.JSONDecodeError:
            pass

        # JSONL 형식 시도 (여러 줄의 JSON)
        lines = raw.strip().split("\n")
        text_parts = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                part = self._extract_from_json(data)
                if part:
                    text_parts.append(part)
            except json.JSONDecodeError:
                # plain text fallback
                text_parts.append(line)

        return "\n".join(text_parts) if text_parts else raw

    def _extract_from_json(self, data: dict | list) -> str:
        """JSON 응답에서 텍스트와 session_id를 추출"""
        if isinstance(data, list):
            # 배열인 경우 각 항목에서 텍스트 추출
            parts = []
            for item in data:
                if isinstance(item, dict):
                    part = self._extract_from_single(item)
                    if part:
                        parts.append(part)
            return "\n".join(parts)
        elif isinstance(data, dict):
            return self._extract_from_single(data)
        return str(data)

    def _extract_from_single(self, item: dict) -> str:
        """단일 JSON 객체에서 텍스트 추출"""
        # session_id 저장
        if "session_id" in item:
            self.session_id = item["session_id"]
            logger.info("Session ID captured: %s", self.session_id)

        # 결과 텍스트 추출 - 다양한 출력 형식 대응
        if "result" in item:
            return str(item["result"])

        if "content" in item:
            content = item["content"]
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                texts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        texts.append(block.get("text", ""))
                return "\n".join(texts)

        if "message" in item:
            return str(item["message"])

        return ""

    def is_alive(self) -> bool:
        return self._alive

    def terminate(self):
        """세션을 종료합니다."""
        self._alive = False
        self.session_id = None
        logger.info("Session terminated")
