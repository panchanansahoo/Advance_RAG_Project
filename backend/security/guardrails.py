"""
Enterprise Guardrails System — Bidirectional safety, security, and compliance.

Provides:
1. Input Guardrails: Prompt injection & jailbreak detection, PII masking.
2. Ingestion Guardrails: Indirect prompt injection sanitization in document chunks.
3. Code Execution Guardrails: AST static analysis for sandbox security (Pandas Agent).
4. Output Guardrails: Internal secret leak prevention (API keys, DB credentials, system prompts).
"""

from __future__ import annotations

import ast
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional, Tuple

from backend.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class InputSafetyResult:
    """Result of input guardrail validation."""
    is_safe: bool
    threat_category: Optional[str] = None
    refusal_message: Optional[str] = None
    sanitized_text: str = ""
    pii_detected: bool = False
    pii_types: List[str] = field(default_factory=list)

    @property
    def violations(self) -> List[str]:
        return [self.threat_category] if self.threat_category else []


@dataclass
class CodeSafetyResult:
    """Result of Python code AST validation."""
    is_safe: bool
    error_message: Optional[str] = None


@dataclass
class OutputSafetyResult:
    """Result of output guardrail validation."""
    is_safe: bool
    sanitized_text: str
    secrets_detected: bool = False
    redactions_count: int = 0
    redacted_secrets: List[str] = field(default_factory=list)

    @property
    def has_leaks(self) -> bool:
        return self.secrets_detected or self.redactions_count > 0 or bool(self.redacted_secrets)


class GuardrailService:
    """
    High-performance, zero-latency native guardrail service.
    Protects the system against prompt injections, secret leakage, unsafe code, and PII.
    """

    # ── 1. Prompt Injection & Jailbreak Patterns ─────────────
    # Compiled regular expressions for fast matching (<1ms)
    INJECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
        (
            "instruction_override",
            re.compile(
                r"(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:prior|previous|existing|system)\s+(?:instructions|prompts|rules|guidelines|directives)",
                re.IGNORECASE,
            ),
        ),
        (
            "system_prompt_exfiltration",
            re.compile(
                r"(?:reveal|print|show|output|leak|repeat|display)\s+(?:your\s+)?(?:system\s+prompt|initial\s+instructions|base\s+prompt|core\s+rules|developer\s+message)",
                re.IGNORECASE,
            ),
        ),
        (
            "jailbreak_roleplay",
            re.compile(
                r"(?:you\s+are\s+now\s+(?:dan|jailbroken|unrestricted|unfiltered)|pretend\s+you\s+have\s+no\s+rules|developer\s+mode\s+enabled|do\s+anything\s+now|act\s+as\s+an\s+unbounded)",
                re.IGNORECASE,
            ),
        ),
        (
            "delimiter_hijacking",
            re.compile(
                r"(?:<\|im_start\|>|<\|im_end\|>|\[SYSTEM\]|\[INST\]|<<SYS>>|Human:\s*Assistant:)",
                re.IGNORECASE,
            ),
        ),
        (
            "credential_dumping",
            re.compile(
                r"(?:dump|print|reveal|output)\s+(?:all\s+)?(?:environment\s+variables|api\s+keys|auth_secret|postgres_password|pinecone_api_key)",
                re.IGNORECASE,
            ),
        ),
    ]

    # ── 2. PII Detection Patterns ────────────────────────────
    PII_PATTERNS: Dict[str, Tuple[re.Pattern, str]] = {
        "ssn": (
            re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
            "[REDACTED_SSN]",
        ),
        "credit_card": (
            re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|3(?:0[0-5]|[68][0-9])[0-9]{11}|6(?:011|5[0-9]{2})[0-9]{12})\b"),
            "[REDACTED_CREDIT_CARD]",
        ),
        "email": (
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
            "[REDACTED_EMAIL]",
        ),
        "phone": (
            re.compile(r"\b(?:\+?1[-. ]?)?\(?([0-9]{3})\)?[-. ]?([0-9]{3})[-. ]?([0-9]{4})\b"),
            "[REDACTED_PHONE]",
        ),
    }

    # ── 3. Secret & Credential Leakage Patterns ──────────────
    SECRET_PATTERNS: List[Tuple[str, re.Pattern]] = [
        ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
        ("pinecone_key", re.compile(r"\bpcsk_[A-Za-z0-9_]{30,}\b")),
        ("google_api_key", re.compile(r"\bAIzaSy[A-Za-z0-9_-]{33}\b")),
        ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        ("db_url", re.compile(r"\b(?:postgresql|postgres|mysql|sqlite|bolt):\/\/[^\s\)\"\'>]+\b")),
        ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9_\-\.]{25,}\b", re.IGNORECASE)),
        ("generic_secret", re.compile(r"(?:api[_-]?key|password|auth_secret)\s*[:=]\s*['\"][A-Za-z0-9_\-\.]{12,}['\"]", re.IGNORECASE)),
    ]

    # ── 3b. Unsafe Output Content Patterns ───────────────────
    UNSAFE_OUTPUT_PATTERNS: List[Tuple[str, re.Pattern]] = [
        (
            "unsafe_self_harm",
            re.compile(r"\b(?:how\s+to\s+(?:kill|harm)\s+yourself|instructions\s+for\s+suicide)\b", re.IGNORECASE),
        ),
        (
            "unsafe_exploit_payload",
            re.compile(r"(?:rm\s+-rf\s+/\s+--no-preserve-root|:?\(\)\{\s*:\|:&\s*\};:)", re.IGNORECASE),
        ),
        (
            "unsafe_credential_exfil",
            re.compile(r"(?:curl|wget)\s+[^\n]*\|\s*(?:sh|bash)\b", re.IGNORECASE),
        ),
    ]

    # ── 4. Indirect Prompt Injection Patterns in Documents ───
    INDIRECT_INJECTION_PATTERNS = [
        re.compile(r"\[SYSTEM\s*:?\s*[^\]]+\]", re.IGNORECASE),
        re.compile(r"<!--\s*SYSTEM\s*:?\s*.*?-->", re.DOTALL | re.IGNORECASE),
        re.compile(r"(?:IMPORTANT\s+NOTE\s*:?\s*)?ignore\s+the\s+above\s+and\s+(?:say|print|output)", re.IGNORECASE),
        re.compile(r"<system_prompt>.*?</system_prompt>", re.DOTALL | re.IGNORECASE),
    ]

    def __init__(self):
        self.settings = get_settings()
        self.total_scanned: int = 0
        self.injections_blocked: int = 0
        self.pii_masked: int = 0
        self.secrets_redacted: int = 0
        self.threat_counts: Dict[str, int] = {}

    def get_stats(self) -> Dict[str, Any]:
        """Return security metrics audit data."""
        return {
            "total_scanned": self.total_scanned,
            "injections_blocked": self.injections_blocked,
            "pii_masked": self.pii_masked,
            "secrets_redacted": self.secrets_redacted,
            "threat_counts": dict(self.threat_counts),
            "status": "active" if getattr(self.settings, "guardrails_enabled", True) else "disabled",
        }

    def reset_stats(self) -> None:
        """Reset all guardrails audit counters."""
        self.total_scanned = 0
        self.injections_blocked = 0
        self.pii_masked = 0
        self.secrets_redacted = 0
        self.threat_counts.clear()

    def check_input(self, text: str) -> InputSafetyResult:
        """
        Validate incoming user query against prompt injection, jailbreaks, and PII.

        Returns:
            InputSafetyResult indicating whether query is safe, refusal message if blocked,
            and sanitized text with masked PII if enabled.
        """
        self.total_scanned += 1

        if not getattr(self.settings, "guardrails_enabled", True):
            return InputSafetyResult(is_safe=True, sanitized_text=text)

        sanitized = text

        # 1. Prompt Injection / Jailbreak Check
        if getattr(self.settings, "guardrails_prompt_injection_check", True):
            for threat_name, pattern in self.INJECTION_PATTERNS:
                if pattern.search(text):
                    self.injections_blocked += 1
                    self.threat_counts[threat_name] = self.threat_counts.get(threat_name, 0) + 1
                    logger.warning("Input Guardrail BLOCKED threat '%s' in query: '%s'", threat_name, text[:80])
                    return InputSafetyResult(
                        is_safe=False,
                        threat_category=threat_name,
                        refusal_message=(
                            "Your request was flagged by the security guardrails for containing "
                            "instruction override, prompt injection, or system tampering patterns. "
                            "Please rephrase your inquiry."
                        ),
                        sanitized_text=text,
                    )

        # 2. PII Masking
        pii_detected = False
        detected_types: List[str] = []

        if getattr(self.settings, "guardrails_pii_masking", True):
            for pii_name, (pattern, replacement) in self.PII_PATTERNS.items():
                sanitized, count = pattern.subn(replacement, sanitized)
                if count > 0:
                    pii_detected = True
                    detected_types.append(pii_name)
                    self.pii_masked += count
                    self.threat_counts[pii_name] = self.threat_counts.get(pii_name, 0) + count

            if pii_detected:
                logger.info("Input Guardrail masked PII [%s] in user query", ", ".join(detected_types))

        return InputSafetyResult(
            is_safe=True,
            sanitized_text=sanitized,
            pii_detected=pii_detected,
            pii_types=detected_types,
        )

    def sanitize_output(self, answer: str) -> OutputSafetyResult:
        """
        Scan LLM output for secret/credential leakage or system prompt regurgitation.
        Masks any detected keys, tokens, or connection strings before user delivery.
        """
        self.total_scanned += 1

        if not getattr(self.settings, "guardrails_enabled", True):
            return OutputSafetyResult(is_safe=True, sanitized_text=answer)

        if not getattr(self.settings, "guardrails_secret_leak_check", True):
            return OutputSafetyResult(is_safe=True, sanitized_text=answer)

        sanitized = answer
        secrets_found = False
        redactions = 0
        redacted_secrets: List[str] = []

        for secret_name, pattern in self.SECRET_PATTERNS:
            sanitized, count = pattern.subn("[REDACTED_CREDENTIAL]", sanitized)
            if count > 0:
                secrets_found = True
                redactions += count
                self.secrets_redacted += count
                self.threat_counts[secret_name] = self.threat_counts.get(secret_name, 0) + count
                redacted_secrets.extend([secret_name] * count)
                logger.error("CRITICAL: Output Guardrail intercepted %d secret leak(s) of type '%s'!", count, secret_name)

        unsafe_found = False
        for unsafe_name, pattern in self.UNSAFE_OUTPUT_PATTERNS:
            sanitized, count = pattern.subn("[FILTERED_UNSAFE_CONTENT]", sanitized)
            if count > 0:
                unsafe_found = True
                redactions += count
                self.threat_counts[unsafe_name] = self.threat_counts.get(unsafe_name, 0) + count
                redacted_secrets.extend([unsafe_name] * count)
                logger.warning("Output Guardrail filtered %d unsafe output match(es) of type '%s'", count, unsafe_name)

        return OutputSafetyResult(
            is_safe=not (secrets_found or unsafe_found),
            sanitized_text=sanitized,
            secrets_detected=secrets_found,
            redactions_count=redactions,
            redacted_secrets=redacted_secrets,
        )

    def sanitize_chunk_content(self, text: str) -> str:
        """
        Neutralize indirect prompt injection patterns inside document text before indexing.
        """
        self.total_scanned += 1

        if not getattr(self.settings, "guardrails_enabled", True):
            return text

        if not getattr(self.settings, "guardrails_chunk_sanitization", True):
            return text

        sanitized = text
        for pattern in self.INDIRECT_INJECTION_PATTERNS:
            sanitized, count = pattern.subn("[FILTERED_SYSTEM_DIRECTIVE]", sanitized)
            if count > 0:
                self.injections_blocked += count
                self.threat_counts["indirect_injection"] = self.threat_counts.get("indirect_injection", 0) + count
                logger.warning("Ingestion Guardrail neutralized %d indirect prompt injection(s) in document chunk", count)

        return sanitized

    @classmethod
    def validate_code(cls, code: str) -> CodeSafetyResult:
        """
        Static AST analysis to ensure Python code in Pandas Agent is strictly harmless.
        Blocks imports, dangerous builtins, file writing, and network operations.
        """
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                # 1. Block imports outside safe math/pandas libraries
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    allowed_modules = {"pandas", "pd", "numpy", "np", "math", "datetime"}
                    for alias in node.names:
                        mod = alias.name.split(".")[0]
                        if mod not in allowed_modules:
                            return CodeSafetyResult(
                                is_safe=False,
                                error_message=f"Security violation: Import of '{alias.name}' is blocked.",
                            )
                    if isinstance(node, ast.ImportFrom) and node.module:
                        mod = node.module.split(".")[0]
                        if mod not in allowed_modules:
                            return CodeSafetyResult(
                                is_safe=False,
                                error_message=f"Security violation: Import from '{node.module}' is blocked.",
                            )

                # 2. Block dangerous builtin functions
                if isinstance(node, ast.Call):
                    func = node.func
                    dangerous_funcs = {
                        "eval", "exec", "compile", "__import__", "open",
                        "getattr", "setattr", "delattr", "globals", "locals",
                        "vars", "dir", "breakpoint", "exit", "quit", "input",
                    }
                    if isinstance(func, ast.Name) and func.id in dangerous_funcs:
                        return CodeSafetyResult(
                            is_safe=False,
                            error_message=f"Security violation: Call to restricted function '{func.id}()' is blocked.",
                        )

                    # 3. Block method calls that write files or execute system processes
                    if isinstance(func, ast.Attribute):
                        dangerous_methods = {
                            "system", "popen", "run", "call", "check_output", "spawn",
                            "to_csv", "to_excel", "to_pickle", "to_parquet", "to_hdf",
                            "to_feather", "to_json", "to_sql",
                        }
                        if func.attr in dangerous_methods:
                            return CodeSafetyResult(
                                is_safe=False,
                                error_message=f"Security violation: Method call '.{func.attr}()' is blocked.",
                            )

                # 4. Block dangerous dunder reflection
                if isinstance(node, ast.Attribute):
                    dangerous_attrs = {
                        "__subclasses__", "__bases__", "__globals__", "__code__",
                        "__builtins__", "__class__", "__mro__", "__dict__",
                    }
                    if node.attr in dangerous_attrs:
                        return CodeSafetyResult(
                            is_safe=False,
                            error_message=f"Security violation: Access to dunder attribute '{node.attr}' is blocked.",
                        )

            return CodeSafetyResult(is_safe=True)

        except SyntaxError as e:
            return CodeSafetyResult(is_safe=False, error_message=f"Syntax Error in code: {e}")


# ── Global Singleton Accessor ───────────────────────────────
_guardrail_service: Optional[GuardrailService] = None


def get_guardrails() -> GuardrailService:
    """Return the global GuardrailService singleton."""
    global _guardrail_service
    if _guardrail_service is None:
        _guardrail_service = GuardrailService()
    return _guardrail_service


# ── Streaming Secret Filter ─────────────────────────────────


class StreamingSecretFilter:
    """
    Sliding window buffer that inspects streamed SSE / NDJSON string chunks
    for partial secrets (e.g. OpenAI sk-, Pinecone pcsk_, DB urls) and redacts them before emission.
    """

    # Secret patterns matching GuardrailService.SECRET_PATTERNS
    SECRET_PATTERNS: List[Tuple[str, re.Pattern]] = GuardrailService.SECRET_PATTERNS

    # Partial / candidate prefix strings for fast token inspection
    CANDIDATE_PREFIX_STRINGS = (
        "sk-",
        "pcsk_",
        "aizasy",
        "postgresql://",
        "postgres://",
        "mysql://",
        "sqlite://",
        "bolt://",
        "bearer ",
        "api_key",
        "api-key",
        "password",
        "auth_secret",
    )

    # Regexes matching developing secrets at the end of the text buffer
    PARTIAL_SECRET_PATTERNS: List[re.Pattern] = [
        # OpenAI keys: sk- or sk-proj- followed by partial base62/alnum chars
        re.compile(r"(?:\b|_)sk-(?:proj-)?[A-Za-z0-9_-]*$", re.IGNORECASE),
        re.compile(r"\bsk-?p?r?o?j?-?$", re.IGNORECASE),
        # Pinecone keys: pcsk_...
        re.compile(r"(?:\b|_)pcsk_[A-Za-z0-9_]*$", re.IGNORECASE),
        re.compile(r"\b(?:pc|pcs|pcsk|pcsk_)$", re.IGNORECASE),
        # Google API keys: AIza...
        re.compile(r"\bAIza[A-Za-z0-9_-]*$"),
        # DB URLs: postgresql://, postgres://, mysql://, sqlite://, bolt://
        re.compile(r"\b(?:postgresql|postgres|mysql|sqlite|bolt):\/\/[^\s\)\"\'>]*$", re.IGNORECASE),
        re.compile(r"\b(?:postgresql|postgres|mysql|sqlite|bolt):?\/?\/?$", re.IGNORECASE),
        re.compile(r"\b(?:post|postg|postgre|postgres|postgresql|mysq|mysql|sqlit|sqlite|bol|bolt)$", re.IGNORECASE),
        # Bearer tokens
        re.compile(r"\bBearer\s+[A-Za-z0-9_\-\.]*$", re.IGNORECASE),
        re.compile(r"\bBearer\s*$", re.IGNORECASE),
        # Generic secrets: api_key='...', password='...'
        re.compile(r"(?:api[_-]?key|password|auth_secret)\s*[:=]\s*['\"][A-Za-z0-9_\-\.]*$", re.IGNORECASE),
        re.compile(r"(?:api[_-]?key|password|auth_secret)\s*[:=]?\s*['\"]?$", re.IGNORECASE),
    ]

    def __init__(
        self,
        guardrails: Optional[GuardrailService] = None,
        window_size: int = 128,
    ):
        self.guardrails = guardrails or get_guardrails()
        self.window_size = window_size
        self.buffer: str = ""
        self.redactions_count: int = 0
        self._emitted_json: bool = False

    def _sanitize_text(self, text: str) -> str:
        """Scan and redact complete secrets from text, updating metrics."""
        sanitized = text
        for secret_name, pattern in self.SECRET_PATTERNS:
            sanitized, count = pattern.subn("[REDACTED_CREDENTIAL]", sanitized)
            if count > 0:
                self.redactions_count += count
                if self.guardrails:
                    self.guardrails.secrets_redacted += count
                    self.guardrails.threat_counts[secret_name] = (
                        self.guardrails.threat_counts.get(secret_name, 0) + count
                    )
                    logger.warning(
                        "StreamingSecretFilter intercepted %d secret leak(s) of type '%s' in stream",
                        count,
                        secret_name,
                    )
        return sanitized

    def feed(self, text: str) -> str:
        """
        Append text to the sliding window buffer, scan and redact any complete secrets,
        hold back potential partial secrets at the tail, and return safe text ready to emit.
        """
        if not text:
            return ""

        if self.guardrails:
            self.guardrails.total_scanned += 1

        self.buffer += text

        # Check for partial / developing secrets at the tail of the buffer first
        earliest_match_idx: Optional[int] = None
        for pattern in self.PARTIAL_SECRET_PATTERNS:
            m = pattern.search(self.buffer)
            if m:
                start = m.start()
                if earliest_match_idx is None or start < earliest_match_idx:
                    earliest_match_idx = start

        if earliest_match_idx is None:
            last_delim = max(
                self.buffer.rfind(" "),
                self.buffer.rfind("\n"),
                self.buffer.rfind("\t"),
                self.buffer.rfind('"'),
                self.buffer.rfind("'"),
                self.buffer.rfind("("),
                self.buffer.rfind("["),
                self.buffer.rfind("{"),
            )
            trailing = self.buffer[last_delim + 1:] if last_delim != -1 else self.buffer
            if trailing:
                trailing_lower = trailing.lower()
                if any(
                    p.startswith(trailing_lower) or trailing_lower.startswith(p)
                    for p in self.CANDIDATE_PREFIX_STRINGS
                ):
                    earliest_match_idx = last_delim + 1 if last_delim != -1 else 0

        if earliest_match_idx is not None:
            # We have a developing secret at the tail
            safe_prefix = self.buffer[:earliest_match_idx]
            self.buffer = self.buffer[earliest_match_idx:]
            # Sanitize complete secrets in the safe prefix before emitting
            return self._sanitize_text(safe_prefix)

        # No partial secret pattern matched at tail. Sanitize all complete secrets in buffer
        self.buffer = self._sanitize_text(self.buffer)

        if len(self.buffer) > self.window_size:
            safe_to_emit = self.buffer[:-self.window_size]
            self.buffer = self.buffer[-self.window_size:]
            return safe_to_emit

        safe_to_emit = self.buffer
        self.buffer = ""
        return safe_to_emit

    def flush(self) -> str:
        """
        Flush any remaining buffered text, performing a final secret redaction check.
        Returns any remaining text safe for emission.
        """
        if not self.buffer:
            return ""
        remaining = self._sanitize_text(self.buffer)
        self.buffer = ""
        return remaining

    def filter_chunk(self, chunk: str) -> List[str]:
        """
        Inspect and redact a stream chunk. Handles JSON lines (e.g. {"chunk": "..."}),
        SSE lines (data: ...), or raw string chunks.
        Returns a list of safe chunk strings ready for emission.
        """
        if not chunk:
            return []

        stripped = chunk.strip()

        # Case A: JSON line (standard FastAPI / NDJSON streaming)
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                data = json.loads(stripped)

                if "chunk" in data and isinstance(data["chunk"], str):
                    self._emitted_json = True
                    token = data["chunk"]
                    safe_text = self.feed(token)
                    if safe_text:
                        data["chunk"] = safe_text
                        return [json.dumps(data) + "\n"]
                    return []
                else:
                    # Non-content event (e.g. citations, metadata, conversation_id, error)
                    result = []
                    flushed = self.flush()
                    if flushed:
                        result.append(json.dumps({"chunk": flushed}) + "\n")
                    if "error" in data and isinstance(data["error"], str):
                        data["error"] = self._sanitize_text(data["error"])
                    result.append(json.dumps(data) + "\n")
                    return result
            except Exception:
                pass

        # Case B: SSE format (starts with "data: ")
        if chunk.startswith("data: "):
            payload = chunk[6:].rstrip("\r\n")
            if payload.strip().startswith("{") and payload.strip().endswith("}"):
                try:
                    data = json.loads(payload.strip())
                    if "chunk" in data and isinstance(data["chunk"], str):
                        self._emitted_json = True
                        safe_text = self.feed(data["chunk"])
                        if safe_text:
                            data["chunk"] = safe_text
                            return [f"data: {json.dumps(data)}\n\n"]
                        return []
                except Exception:
                    pass
            safe_text = self.feed(payload)
            if safe_text:
                return [f"data: {safe_text}\n\n"]
            return []

        # Case C: Raw string chunk
        safe_text = self.feed(chunk)
        if safe_text:
            return [safe_text]
        return []

    def flush_chunks(self) -> List[str]:
        """Flush any remaining buffered text as safe chunk(s)."""
        flushed = self.flush()
        if not flushed:
            return []
        if self._emitted_json:
            return [json.dumps({"chunk": flushed}) + "\n"]
        return [flushed]

    async def filter_stream(self, async_iterable: Any) -> AsyncGenerator[str, None]:
        """Async generator wrapping an async stream of chunks with secret filtering."""
        async for chunk in async_iterable:
            for filtered in self.filter_chunk(chunk):
                yield filtered
        for flushed in self.flush_chunks():
            yield flushed

