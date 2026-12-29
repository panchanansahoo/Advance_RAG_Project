"""
Pandas Agent for executing LLM-generated code against CSV/Excel files.

Phase 4 component.
"""

from __future__ import annotations

import logging
import ast
import os
import time
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
import traceback
import asyncio
from typing import Dict, Any, List, Optional, Tuple, Union

import pandas as pd
from backend.generation.llm import get_llm
from backend.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """A single cached DataFrame entry with timestamp metadata."""
    df: pd.DataFrame
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)

    def __getitem__(self, item: str) -> Any:
        return getattr(self, item)

    def __setitem__(self, item: str, value: Any) -> None:
        setattr(self, item, value)


class DataFrameCache:
    """
    Thread-safe in-memory LRU cache with TTL eviction for parsed pandas DataFrames.
    Cache key: (file_path, file_mtime).
    """

    def __init__(
        self,
        max_size: Optional[int] = None,
        ttl_seconds: Optional[float] = None,
    ):
        settings = get_settings()
        self.max_size: int = (
            max_size
            if max_size is not None
            else getattr(settings, "pandas_cache_max_size", 10)
        )
        self.ttl: float = (
            ttl_seconds
            if ttl_seconds is not None
            else float(getattr(settings, "pandas_cache_ttl_seconds", 3600.0))
        )
        self._cache: OrderedDict[Tuple[str, float], CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits: int = 0
        self.misses: int = 0

    def _normalize_key(
        self,
        key_or_path: Union[str, Tuple[str, float]],
        mtime: Optional[float] = None,
    ) -> Tuple[str, float]:
        """Normalize a path or (path, mtime) tuple into a canonical key."""
        if isinstance(key_or_path, tuple) and len(key_or_path) == 2:
            path, file_mtime = key_or_path
            return str(path), float(file_mtime)

        path = str(key_or_path)
        if mtime is None:
            try:
                file_mtime = os.path.getmtime(path)
            except OSError:
                file_mtime = 0.0
        else:
            file_mtime = float(mtime)
        return path, file_mtime

    def get(
        self,
        key_or_path: Union[str, Tuple[str, float]],
        mtime: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Retrieve a copy of the cached DataFrame if present and not expired.
        Returns None on cache miss or expiration.
        """
        with self._lock:
            path, req_mtime = self._normalize_key(key_or_path, mtime)
            cache_key = (path, req_mtime)

            entry = self._cache.get(cache_key)
            if entry is None:
                # Also try normalized absolute path key
                abs_key = (os.path.abspath(path), req_mtime)
                entry = self._cache.get(abs_key)
                if entry is not None:
                    cache_key = abs_key

            if entry is None:
                self.misses += 1
                return None

            now = time.time()
            # TTL check
            if self.ttl > 0 and (now - entry.created_at > self.ttl):
                del self._cache[cache_key]
                self.misses += 1
                return None

            # LRU update: move to end
            self._cache.move_to_end(cache_key)
            entry.last_accessed = now
            self.hits += 1
            return entry.df.copy()

    def set(
        self,
        key_or_path: Union[str, Tuple[str, float]],
        df: pd.DataFrame,
        mtime: Optional[float] = None,
    ) -> None:
        """
        Store a copy of the DataFrame in the cache under (file_path, file_mtime).
        Evicts expired entries and enforces max_size via LRU eviction.
        """
        with self._lock:
            path, req_mtime = self._normalize_key(key_or_path, mtime)
            cache_key = (path, req_mtime)
            now = time.time()

            # Evict expired entries
            if self.ttl > 0:
                expired = [
                    k for k, v in self._cache.items()
                    if (now - v.created_at > self.ttl)
                ]
                for k in expired:
                    del self._cache[k]

            # If key already in cache, update and move to end
            if cache_key in self._cache:
                self._cache[cache_key] = CacheEntry(
                    df=df.copy(),
                    created_at=now,
                    last_accessed=now,
                )
                self._cache.move_to_end(cache_key)
                return

            # Invalidate any stale entries for the same file path with different mtime
            stale_keys = [
                k for k in self._cache
                if k[0] == path or os.path.abspath(k[0]) == os.path.abspath(path)
            ]
            for k in stale_keys:
                del self._cache[k]

            # Enforce max_size via LRU eviction
            while len(self._cache) >= self.max_size:
                self._cache.popitem(last=False)

            self._cache[cache_key] = CacheEntry(
                df=df.copy(),
                created_at=now,
                last_accessed=now,
            )

    def invalidate(self, path: str) -> None:
        """Remove any cached entries for the specified file path."""
        with self._lock:
            keys_to_del = [
                k for k in self._cache
                if k[0] == path or os.path.abspath(k[0]) == os.path.abspath(path)
            ]
            for k in keys_to_del:
                del self._cache[k]

    def clear(self) -> None:
        """Clear all cached entries and reset metrics."""
        with self._lock:
            self._cache.clear()
            self.hits = 0
            self.misses = 0

    def get_stats(self) -> Dict[str, Any]:
        """Return cache metrics and state."""
        with self._lock:
            return {
                "size": len(self._cache),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl,
                "hits": self.hits,
                "misses": self.misses,
                "keys": list(self._cache.keys()),
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)

    def __contains__(self, item: Any) -> bool:
        with self._lock:
            now = time.time()
            if isinstance(item, tuple) and len(item) == 2:
                path, mtime = item
                key = (str(path), float(mtime))
                if key in self._cache:
                    if self.ttl > 0 and (now - self._cache[key].created_at > self.ttl):
                        del self._cache[key]
                        return False
                    return True
                abs_key = (os.path.abspath(str(path)), float(mtime))
                if abs_key in self._cache:
                    if self.ttl > 0 and (now - self._cache[abs_key].created_at > self.ttl):
                        del self._cache[abs_key]
                        return False
                    return True
                return False

            if isinstance(item, str):
                for k in list(self._cache.keys()):
                    if k[0] == item or os.path.abspath(k[0]) == os.path.abspath(item):
                        if self.ttl > 0 and (now - self._cache[k].created_at > self.ttl):
                            del self._cache[k]
                            continue
                        return True
                return False
            return False

    def __getitem__(self, item: Any) -> pd.DataFrame:
        val = self.get(item)
        if val is None:
            raise KeyError(item)
        return val

    def __setitem__(self, item: Any, df: pd.DataFrame) -> None:
        self.set(item, df)

    def __iter__(self):
        with self._lock:
            return iter(list(self._cache.keys()))


# Module-level shared DataFrame cache instance
dataframe_cache = DataFrameCache()


def get_dataframe_cache() -> DataFrameCache:
    """Get the module-level DataFrame cache singleton."""
    return dataframe_cache


class PandasAgent:
    """
    Executes analytical queries on tabular data files (CSV, Excel) by 
    having an LLM generate Python Pandas code, running the code safely, 
    and then summarizing the result.
    """

    def __init__(self, cache: Optional[DataFrameCache] = None):
        self.settings = get_settings()
        self.cache: DataFrameCache = cache if cache is not None else dataframe_cache

    async def run(self, query: str, file_paths: List[str]) -> str:
        """
        Execute a user query against a list of file paths (CSV/XLSX).
        """
        if not file_paths:
            return "No tabular files provided to analyze."

        # Read samples to provide schema context to the LLM
        schemas = {}
        for idx, path in enumerate(file_paths):
            try:
                try:
                    file_mtime = os.path.getmtime(path)
                except OSError:
                    file_mtime = None

                # Check cache first to avoid re-reading from disk
                cached_df = self.cache.get(path, file_mtime) if file_mtime is not None else None
                if cached_df is not None:
                    df = cached_df.head(5)
                    total_rows = len(cached_df)
                else:
                    if path.lower().endswith((".xlsx", ".xls")):
                        df = pd.read_excel(path, nrows=5)
                        df_full = pd.read_excel(path)
                    else:
                        df = pd.read_csv(path, nrows=5)
                        df_full = pd.read_csv(path)
                    if file_mtime is not None:
                        self.cache.set(path, df_full, file_mtime)
                    else:
                        self.cache.set(path, df_full)
                    total_rows = len(df_full)

                schemas[f"df_{idx}"] = {
                    "path": path,
                    "mtime": file_mtime,
                    "columns": list(df.columns),
                    "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
                    "sample": df.head(2).to_dict(orient="records"),
                    "total_rows": total_rows,
                }
            except Exception as e:
                logger.warning("Failed to load schema for %s: %s", path, e)

        if not schemas:
            return "I couldn't read the data tables in the provided spreadsheet files. Please verify the file format and try again."

        # Step 1: Generate Code
        code = await self._generate_code(query, schemas)
        if not code:
            return "I couldn't determine how to calculate the answer from this spreadsheet. Please try rephrasing your question."

        # Step 2: Execute Code
        result = await self._execute_code(code, schemas)

        # Step 2.5: Retry with error feedback if first execution failed
        if isinstance(result, str) and result.startswith(("Execution Error:", "Syntax Error")):
            logger.info("First code execution failed, retrying with error feedback")
            code_retry = await self._generate_code(
                query, schemas,
                error_feedback=f"The previous code failed with: {result}. Please fix and try again.",
            )
            if code_retry:
                result = await self._execute_code(code_retry, schemas)

        # Step 3: Summarize Result
        final_answer = await self._summarize_result(query, result)
        return final_answer

    async def _generate_code(self, query: str, schemas: Dict[str, Any], error_feedback: str = "") -> str:
        """Ask the LLM to generate Pandas code."""
        llm = get_llm()
        
        schema_desc = ""
        for df_name, info in schemas.items():
            schema_desc += f"\nDataframe Name: `{df_name}` (loaded from {info['path']})\n"
            schema_desc += f"Columns: {info['columns']}\n"
            schema_desc += f"Types: {info['dtypes']}\n"
            schema_desc += f"Total Rows: {info.get('total_rows', 'unknown')}\n"
            schema_desc += f"Sample Row: {info['sample']}\n"

        system_prompt = (
            "You are an expert Python data analyst. The user has asked a question about some tabular data files. "
            "I have already loaded these files into memory as Pandas DataFrames. "
            f"Here are the schemas for the available DataFrames:\n{schema_desc}\n\n"
            "Your task is to write a Python script using pandas to answer the user's question. "
            "Rules:\n"
            "1. The dataframes are already loaded and named df_0, df_1, etc. Do NOT write `pd.read_csv` or `pd.read_excel`.\n"
            "2. Compute the answer and assign the final result (a number, string, or small summary dataframe) "
            "to a variable named `result`.\n"
            "3. Do NOT print the result.\n"
            "4. Return ONLY valid Python code inside a ```python block. No explanations.\n"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Query: {query}"}
        ]

        if error_feedback:
            messages.append({"role": "user", "content": error_feedback})

        try:
            response = await llm.generate(messages, temperature=0.0, max_tokens=300)
            
            # Extract code block
            if "```python" in response:
                code = response.split("```python")[1].split("```")[0].strip()
            elif "```" in response:
                code = response.split("```")[1].strip()
            else:
                code = response.strip()
                
            logger.info("Generated Pandas code:\n%s", code)
            return code
        except Exception as e:
            logger.error("Failed to generate pandas code: %s", e)
            return ""

    async def _execute_code(self, code: str, schemas: Dict[str, Any]) -> str:
        """Safely execute the generated Pandas code with hardened security checks."""

        # ── Security Check: comprehensive AST analysis via GuardrailService ──
        from backend.security.guardrails import GuardrailService

        code_check = GuardrailService.validate_code(code)
        if not code_check.is_safe:
            return f"Execution Error: {code_check.error_message}"

        # Load the full dataframes into the local execution context (using cache if mtime matches)
        exec_locals = {}
        for df_name, info in schemas.items():
            path = info["path"]
            mtime = info.get("mtime")
            if mtime is None:
                try:
                    mtime = os.path.getmtime(path)
                except OSError:
                    mtime = None

            cached_df = self.cache.get(path, mtime) if mtime is not None else None
            if cached_df is not None:
                logger.debug("DataFrame cache HIT for %s", path)
                exec_locals[df_name] = cached_df.copy()
            else:
                logger.debug("DataFrame cache MISS for %s", path)
                if path.lower().endswith((".xlsx", ".xls")):
                    df = pd.read_excel(path)
                else:
                    df = pd.read_csv(path)
                if mtime is not None:
                    self.cache.set(path, df, mtime)
                else:
                    self.cache.set(path, df)
                exec_locals[df_name] = df.copy()

        import numpy as np

        exec_globals = {
            "pd": pd,
            "np": np,
            "__builtins__": {
                "range": range, "len": len, "sum": sum, "min": min, "max": max,
                "abs": abs, "round": round, "int": int, "float": float, "str": str,
                "list": list, "dict": dict, "set": set, "bool": bool,
                "tuple": tuple, "sorted": sorted, "enumerate": enumerate,
                "zip": zip, "map": map, "filter": filter, "reversed": reversed,
                "True": True, "False": False, "None": None,
                "isinstance": isinstance, "type": type, "print": lambda *a, **k: None,
                "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
                "KeyError": KeyError, "IndexError": IndexError,
            }
        }

        def run_exec():
            try:
                exec(code, exec_globals, exec_locals)
                return exec_locals.get("result", "Execution successful but `result` variable was not set.")
            except Exception as e:
                logger.error("Pandas code execution failed: %s\n%s", e, traceback.format_exc())
                return f"Execution Error: {e}"

        try:
            # Run in a separate thread to avoid blocking the async event loop
            loop = asyncio.get_running_loop()
            result_obj = await asyncio.wait_for(
                loop.run_in_executor(None, run_exec),
                timeout=self.settings.pandas_execution_timeout
            )
            
            # Format output
            if isinstance(result_obj, pd.DataFrame):
                return result_obj.to_markdown()
            elif isinstance(result_obj, pd.Series):
                return result_obj.to_frame().to_markdown()
            else:
                return str(result_obj)
                
        except asyncio.TimeoutError:
            return f"Execution Timeout: Code took longer than {self.settings.pandas_execution_timeout} seconds."
        except Exception as e:
            logger.error("Unexpected error during pandas execution: %s", e)
            return f"Unexpected Error: {e}"

    async def _summarize_result(self, query: str, execution_result: str) -> str:
        """Formulate a natural language answer based on the execution result."""
        llm = get_llm()
        
        system_prompt = (
            "You are a helpful data analyst. The user asked a question about spreadsheet data. "
            "Based on the execution result provided, formulate a clear, concise, and natural language answer to the user's question.\n\n"
            "RULES:\n"
            "- Never mention programming terms, Python, code snippets, syntax, libraries, or stack traces.\n"
            "- If an error or limitation occurred, explain politely in simple non-technical words and advise how to adjust the question.\n"
            "- If the result contains calculated numbers or tables, present them clearly."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"User Query: {query}\n\nExecution Result:\n{execution_result}"}
        ]

        try:
            return await llm.generate(messages, temperature=0.3, max_tokens=300)
        except Exception as e:
            logger.error("Failed to summarize result: %s", e)
            from backend.utils.error_sanitizer import sanitize_error_message
            return sanitize_error_message(
                execution_result,
                default_fallback="I was unable to complete the calculation on this spreadsheet data. Please check your question or column names and try again.",
            )
