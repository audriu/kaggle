"""Model backends: SGLang OpenAI-compatible client (Flash-Next / Qwen4), stateful CoachConvo, and MockBackend."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import re
import signal
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from PIL import Image

COACH_THINK = 2000
CONVO_TRIM_AT = 44000
CONVO_KEEP_PAIRS = 3

COACH_STATS: dict[str, Any] = {
    "calls": 0, "fallbacks": 0, "think_chars": 0, "seconds": 0.0,
    "prompt_tokens": 0, "cached_tokens": 0, "trims": 0, "errors": 0, "think_in_content": 0,
}


class CoachConvo:
    """Per-game stateful coach conversation with prefix-cache-friendly append-only history."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.turns = 0
        self.trims = 0
        self.tokens = 0
        self.think_in_content = False

    def add(self, user: dict[str, Any], out: str, thought: str, size: int) -> None:
        a: dict[str, Any] = {"role": "assistant", "content": out}
        if thought and self.think_in_content:
            a["content"] = "<think>\n" + thought + "\n</think>\n\n" + out
        elif thought:
            a["reasoning_content"] = thought
        self.messages += [user, a]
        self.turns += 1
        self.tokens = size


class SGLangBackend:
    """OpenAI-compatible SGLang backend supporting Qwen3.8-Flash-Next and Qwen4-35B-A3B."""

    timing = {
        "ACT_SECONDS": 0.0,       # no artificial sleep padding!
        "PLAN_EVERY_S": 14.0,
        "PLAN_MIN_GAP_S": 5.0,
        "ACT_MAX_TOKENS": 64,
        "PLAN_MAX_TOKENS": 1200,
    }

    def __init__(self, url: str, model: str, jpeg_quality: int = 88) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.jpeg_quality = jpeg_quality

    def _data_url(self, im: Image.Image) -> str:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=self.jpeg_quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def _post_full(self, body: dict[str, Any], timeout: float) -> tuple[dict[str, Any], dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return d["choices"][0], d.get("usage") or {}

    def generate(
        self,
        system: str,
        images: list[Image.Image],
        text: str,
        prefill: str,
        max_new: int,
        mode: str,
        convo: CoachConvo | None = None,
    ) -> str:
        if mode == "plan" and convo is not None:
            return self._converse(convo, system, images, text, prefill, max_new)
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": self._data_url(im)}} for im in images
        ]
        content.append({"type": "text", "text": text})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "max_tokens": int(max_new),
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": True,
        }
        if mode == "line":
            body["stop"] = ["\n"]
        ch, _ = self._post_full(body, timeout=15.0 if mode == "line" else 60.0)
        msg = ch.get("message") or {}
        out = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        out = re.sub(r"(?s)<think>.*?</think>", "", out).strip()
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(":").upper()):
            out = prefill + " " + out
        return out

    def _converse(
        self,
        convo: CoachConvo,
        system: str,
        images: list[Image.Image],
        text: str,
        prefill: str,
        max_new: int,
    ) -> str:
        t0 = time.time()
        user: dict[str, Any] = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": self._data_url(im)}} for im in images
            ] + [{"type": "text", "text": text}],
        }
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + convo.messages + [user],
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": COACH_THINK + int(max_new),
            "skip_special_tokens": True,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }
        try:
            ch, usage = self._post_full(body, timeout=150.0)
        except urllib.error.HTTPError as e:
            COACH_STATS["errors"] += 1
            if e.code in (400, 422) and not convo.think_in_content and any("reasoning_content" in m for m in convo.messages):
                convo.think_in_content = True
                COACH_STATS["think_in_content"] = 1
                for m in convo.messages:
                    r = m.pop("reasoning_content", None)
                    if r:
                        m["content"] = "<think>\n" + r + "\n</think>\n\n" + m["content"]
                body["messages"] = [{"role": "system", "content": system}] + convo.messages + [user]
                ch, usage = self._post_full(body, timeout=150.0)
            else:
                convo.tokens = 10**9
                raise
        except Exception:
            COACH_STATS["errors"] += 1
            convo.tokens = 10**9
            raise

        msg = ch.get("message") or {}
        out = re.sub(r"(?s)<think>.*?</think>", "", (msg.get("content") or "")).strip()
        thought = (msg.get("reasoning_content") or "").strip()
        COACH_STATS["calls"] += 1
        COACH_STATS["think_chars"] += len(thought)
        COACH_STATS["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        COACH_STATS["cached_tokens"] += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        size = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)

        if not out or ch.get("finish_reason") == "length" or "SCREEN" not in out.upper():
            COACH_STATS["fallbacks"] += 1
            fb = json.loads(json.dumps(body))
            fb.update(
                temperature=0.0,
                top_p=1.0,
                top_k=1,
                max_tokens=int(max_new),
                chat_template_kwargs={"enable_thinking": False, "preserve_thinking": True},
            )
            last = fb["messages"][-1]["content"][-1]
            last["text"] = (
                last["text"]
                + "\n\nYOUR ANALYSIS SO FAR (unfinished):\n"
                + thought[-3000:]
                + "\n\nNow reply in exactly the required format."
            )
            ch2, usage2 = self._post_full(fb, timeout=60.0)
            out = ((ch2.get("message") or {}).get("content") or "").strip()
            size = max(size, int(usage2.get("prompt_tokens") or 0) + int(usage2.get("completion_tokens") or 0))

        COACH_STATS["seconds"] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(":").upper()):
            out = prefill + " " + out
        convo.add(user, out, thought, size)
        return out

    def warmup(self) -> None:
        for w, h in ((1024, 640), (1024, 576)):
            img = Image.new("RGB", (w, h), (40, 44, 52))
            self.generate("Reply with one word.", [img], "Say ok.", "", 4, "line")


class BackgroundCoach:
    """Single-worker async executor for non-blocking background planning."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.current = None

    def available(self) -> bool:
        return self.current is None or self.current.done()

    def start(self, request: tuple[Any, ...]):
        self.current = self.pool.submit(self.client.generate, *request)
        return self.current


class BackendManager:
    """Manages SGLang server health, warmup, and crash recovery."""

    def __init__(
        self,
        url: str,
        model: str,
        health_fn: Callable[[float], bool],
        relaunch_fn: Callable[[], Any] | None = None,
        get_proc_fn: Callable[[], Any] | None = None,
        start_time: float | None = None,
    ) -> None:
        self.backend_client = SGLangBackend(url, model)
        self._health_fn = health_fn
        self._relaunch_fn = relaunch_fn
        self._get_proc_fn = get_proc_fn
        self._start_time = start_time or time.time()
        self.state = "starting"
        self.errors = 0
        self.relaunches = 0
        self._last_poll = 0.0
        self.timing = SGLangBackend.timing

    def _relaunch(self, why: str) -> None:
        print(f"SGLang problem: {why}", flush=True)
        if self.relaunches >= 2 or self._relaunch_fn is None:
            return
        self.relaunches += 1
        proc = self._get_proc_fn() if self._get_proc_fn else None
        with contextlib.suppress(Exception):
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=60)
        time.sleep(5)
        self._relaunch_fn()
        self.state = "starting"

    def ready(self) -> bool:
        if self.state == "ready":
            return True
        now = time.time()
        if now - self._last_poll < 3.0:
            return False
        self._last_poll = now
        if self._health_fn(1.5):
            try:
                self.backend_client.warmup()
                self.state = "ready"
                self.errors = 0
                print(f"Model server ready at +{now - self._start_time:.0f}s", flush=True)
                return True
            except Exception as e:
                print("Model warmup failed:", repr(e)[:200], flush=True)
        proc = self._get_proc_fn() if self._get_proc_fn else None
        if proc is not None and proc.poll() is not None:
            self._relaunch(f"server exited with code {proc.returncode}")
        return False

    def wait_until(self, deadline_s: float, poll: float = 2.0) -> bool:
        while time.time() - self._start_time < deadline_s:
            if self.ready():
                return True
            proc = self._get_proc_fn() if self._get_proc_fn else None
            if proc is not None and proc.poll() is not None and self.relaunches >= 2:
                raise RuntimeError("SGLang server keeps exiting; check serve.log")
            time.sleep(poll)
        return self.ready()

    def generate(self, *args, **kwargs) -> str:
        try:
            out = self.backend_client.generate(*args, **kwargs)
            self.errors = 0
            return out
        except Exception:
            self.errors += 1
            if self.errors >= 3 and not self._health_fn(2.0):
                self.state = "starting"
                proc = self._get_proc_fn() if self._get_proc_fn else None
                if proc is not None and proc.poll() is not None:
                    self._relaunch(f"server exited with code {proc.returncode}")
            raise


class MockBackend:
    """Deterministic local mock backend for unit & Chromium harness smoke tests without a GPU."""

    timing = {
        "ACT_SECONDS": 0.0,
        "PLAN_EVERY_S": 6.0,
        "PLAN_MIN_GAP_S": 2.0,
        "ACT_MAX_TOKENS": 64,
        "PLAN_MAX_TOKENS": 400,
    }

    def __init__(self, act_reply: str = "hold ArrowRight 400", plan_reply: str | None = None) -> None:
        self.act_reply = act_reply
        self.plan_reply = plan_reply or (
            "SCREEN: active game screen\n"
            "SCORE: 10\n"
            "LEARNED: arrow keys move\n"
            "REFLECT: none\n"
            "PLAN: keep moving and avoid hazards\n"
            "MODE: live\n"
            "ACT: tap Space\n"
            "CODE: none"
        )
        self.act_calls = 0
        self.plan_calls = 0

    def ready(self) -> bool:
        return True

    def generate(self, system, images, text, prefill, max_new, mode, convo=None) -> str:
        if mode == "plan":
            self.plan_calls += 1
            if convo is not None:
                convo.add({"role": "user", "content": text}, self.plan_reply, "mock thought", 500)
            return self.plan_reply
        self.act_calls += 1
        return self.act_reply
