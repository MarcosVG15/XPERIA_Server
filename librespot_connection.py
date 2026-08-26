"""Audio plane: async client for the go-librespot daemon.

go-librespot runs as a separate process on the Pi. It owns the Spotify session
and the ALSA output; this module only issues commands and relays events. No
audio ever passes through Python.

Everything version-sensitive lives in Endpoints/VOLUME_MAX below, so if your
go-librespot build differs it is a one-line fix. Sanity check with:

    curl http://127.0.0.1:3678/status
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, AsyncIterator

import httpx
import websockets

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = os.getenv("LIBRESPOT_URL", "http://127.0.0.1:3678")

# go-librespot expresses volume as an integer 0..VOLUME_MAX. This module's public
# API takes a 0.0..1.0 float and converts. If your build wants a percentage,
# set this to 100.
VOLUME_MAX = 65535


class Endpoints:
    status = "/status"
    play = "/player/play"
    pause = "/player/pause"
    resume = "/player/resume"
    next = "/player/next"
    prev = "/player/prev"
    seek = "/player/seek"
    volume = "/player/volume"
    repeat = "/player/repeat_context"
    shuffle = "/player/shuffle_context"
    events = "/events"  # websocket


class LibrespotError(RuntimeError):
    """The daemon rejected a command or could not be reached."""


class LibrespotConnection:
    """Commands and events for the local go-librespot daemon."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, *, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)
        self._ws_url = self.base_url.replace("http://", "ws://").replace(
            "https://", "wss://"
        ) + Endpoints.events

    async def aclose(self) -> None:
        await self._http.aclose()

    # ---- plumbing --------------------------------------------------------

    async def _post(self, path: str, body: dict | None = None) -> dict | None:
        try:
            r = await self._http.post(path, json=body or {})
        except httpx.RequestError as exc:
            raise LibrespotError(f"daemon unreachable at {self.base_url}: {exc}") from exc
        if r.status_code >= 400:
            raise LibrespotError(f"{path} -> {r.status_code}: {r.text.strip()}")
        if not r.content:
            return None
        try:
            return r.json()
        except ValueError:
            return None

    async def _get(self, path: str) -> dict:
        try:
            r = await self._http.get(path)
        except httpx.RequestError as exc:
            raise LibrespotError(f"daemon unreachable at {self.base_url}: {exc}") from exc
        if r.status_code >= 400:
            raise LibrespotError(f"{path} -> {r.status_code}: {r.text.strip()}")
        return r.json()

    # ---- transport control ----------------------------------------------

    async def play(self, uri: str, *, paused: bool = False, skip_to: str | None = None):
        """Start playback of a Spotify URI (track, album, playlist or artist)."""
        body: dict[str, Any] = {"uri": uri, "paused": paused}
        if skip_to:
            body["skip_to_uri"] = skip_to
        return await self._post(Endpoints.play, body)

    async def pause(self):
        return await self._post(Endpoints.pause)

    async def resume(self):
        return await self._post(Endpoints.resume)

    async def next(self):
        return await self._post(Endpoints.next)

    async def previous(self):
        return await self._post(Endpoints.prev)

    async def seek(self, position_ms: int):
        return await self._post(Endpoints.seek, {"position": int(position_ms)})

    async def set_volume(self, level: float):
        """Set volume from a 0.0-1.0 float."""
        level = max(0.0, min(1.0, float(level)))
        return await self._post(
            Endpoints.volume, {"volume": round(level * VOLUME_MAX)}
        )

    async def set_repeat(self, enabled: bool):
        return await self._post(Endpoints.repeat, {"repeat_context": bool(enabled)})

    async def set_shuffle(self, enabled: bool):
        return await self._post(Endpoints.shuffle, {"shuffle_context": bool(enabled)})

    async def status(self) -> dict:
        return await self._get(Endpoints.status)

    # ---- lifecycle -------------------------------------------------------

    async def wait_until_ready(self, timeout: float = 30.0, interval: float = 1.0) -> bool:
        """Poll /status until the daemon answers.

        systemd starts both units at once, so FastAPI regularly wins the race.
        Returns False on timeout rather than raising -- a speaker that boots
        without a Spotify session is still a working device.
        """
        deadline = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < deadline:
            try:
                await self.status()
                log.info("go-librespot is up at %s", self.base_url)
                return True
            except LibrespotError:
                await asyncio.sleep(interval)
        log.warning("go-librespot not reachable after %.0fs", timeout)
        return False

    # ---- events ----------------------------------------------------------

    async def events(self) -> AsyncIterator[dict]:
        """Yield daemon events forever, reconnecting with backoff.

        This is the only way to learn about playback changes driven from a
        phone over Spotify Connect, which is most of them in practice.
        """
        backoff = 1.0
        while True:
            try:
                async with websockets.connect(self._ws_url) as ws:
                    log.info("event stream connected")
                    backoff = 1.0
                    async for raw in ws:
                        try:
                            yield json.loads(raw)
                        except json.JSONDecodeError:
                            log.debug("dropped non-JSON event frame")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("event stream lost (%s); retrying in %.0fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
