"""XPERIA server: HTTP facade over the metadata and audio planes.

    search  -> SpotifyConnection   (Web API: what exists)
    play    -> LibrespotConnection (go-librespot: what comes out of the speaker)

The join between them is the Spotify URI. Run with:

    uvicorn middle_man:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from librespot_connection import LibrespotConnection, LibrespotError
from sporitfy_connection import SpotifyAuthError, SpotifyConnection

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("xperia")


class Hub:
    """Fan-out of player events to connected UI clients."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def add(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.add(ws)

    async def drop(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, message: dict) -> None:
        async with self._lock:
            targets = list(self._clients)
        dead = []
        for ws in targets:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            await self.drop(ws)


class PlayerState:
    """Last known playback state, kept warm by the event pump.

    Serving /status from here rather than round-tripping to the daemon keeps the
    UI responsive and means phone-driven changes show up without polling.
    """

    def __init__(self) -> None:
        self.raw: dict = {}
        self.track: dict | None = None
        self.uri: str | None = None

    def snapshot(self) -> dict:
        return {"player": self.raw, "track": self.track}


async def _pump_events(app: FastAPI) -> None:
    """Relay daemon events into cached state and out to UI clients."""
    player: LibrespotConnection = app.state.player
    meta: SpotifyConnection = app.state.meta
    state: PlayerState = app.state.player_state
    hub: Hub = app.state.hub

    async for event in player.events():
        try:
            payload = event.get("data") or {}
            state.raw = {**state.raw, **payload, "event": event.get("type")}

            # Only pay for a metadata lookup when the track actually changes.
            uri = payload.get("uri") or payload.get("track_uri")
            if uri and uri != state.uri:
                state.uri = uri
                state.track = await meta.enrich(uri)

            await hub.broadcast({"type": event.get("type"), **state.snapshot()})
        except Exception:
            log.exception("failed handling event %s", event.get("type"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.meta = SpotifyConnection()
    app.state.player = LibrespotConnection()
    app.state.player_state = PlayerState()
    app.state.hub = Hub()

    # Non-fatal: the box should still boot and serve search if Spotify is down.
    await app.state.player.wait_until_ready(timeout=30.0)

    app.state.pump = asyncio.create_task(_pump_events(app))
    try:
        yield
    finally:
        app.state.pump.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await app.state.pump
        await app.state.player.aclose()
        await app.state.meta.aclose()


app = FastAPI(title="XPERIA Server", lifespan=lifespan)


def get_player() -> LibrespotConnection:
    return app.state.player


def get_meta() -> SpotifyConnection:
    return app.state.meta


class PlayRequest(BaseModel):
    uri: str = Field(..., description="spotify:track:… / album / playlist / artist")
    paused: bool = False
    skip_to: str | None = None


class VolumeRequest(BaseModel):
    level: float = Field(..., ge=0.0, le=1.0)


class SeekRequest(BaseModel):
    position_ms: int = Field(..., ge=0)


class ToggleRequest(BaseModel):
    enabled: bool


@contextlib.asynccontextmanager
async def _daemon_errors():
    """Translate daemon failures into 503 rather than a 500 traceback."""
    try:
        yield
    except LibrespotError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


# ---- metadata plane ------------------------------------------------------

@app.get("/search")
async def search_music(
    q: str = Query(..., min_length=1),
    types: str = Query("track", description="comma separated: track,album,artist,playlist"),
    limit: int = Query(20, ge=1, le=50),
    meta: SpotifyConnection = Depends(get_meta),
):
    try:
        return await meta.search_music(q, types=[t.strip() for t in types.split(",")], limit=limit)
    except SpotifyAuthError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/track/{track_id}")
async def get_track(track_id: str, meta: SpotifyConnection = Depends(get_meta)):
    try:
        return await meta.get_track(track_id)
    except SpotifyAuthError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/playlist/{playlist_id}/tracks")
async def get_playlist_tracks(playlist_id: str, meta: SpotifyConnection = Depends(get_meta)):
    try:
        return await meta.get_playlist_tracks(playlist_id)
    except SpotifyAuthError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# ---- audio plane ---------------------------------------------------------

@app.post("/play")
async def play(req: PlayRequest, player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.play(req.uri, paused=req.paused, skip_to=req.skip_to)
    return {"ok": True, "uri": req.uri}


@app.post("/pause")
async def pause(player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.pause()
    return {"ok": True}


@app.post("/resume")
async def resume(player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.resume()
    return {"ok": True}


@app.post("/next")
async def next_track(player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.next()
    return {"ok": True}


@app.post("/previous")
async def previous_track(player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.previous()
    return {"ok": True}


@app.post("/seek")
async def seek(req: SeekRequest, player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.seek(req.position_ms)
    return {"ok": True}


@app.post("/volume")
async def volume(req: VolumeRequest, player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.set_volume(req.level)
    return {"ok": True, "level": req.level}


@app.post("/shuffle")
async def shuffle(req: ToggleRequest, player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.set_shuffle(req.enabled)
    return {"ok": True}


@app.post("/repeat")
async def repeat(req: ToggleRequest, player: LibrespotConnection = Depends(get_player)):
    async with _daemon_errors():
        await player.set_repeat(req.enabled)
    return {"ok": True}


# ---- state ---------------------------------------------------------------

@app.get("/status")
async def status(fresh: bool = False, player: LibrespotConnection = Depends(get_player)):
    """Cached player state; pass ?fresh=true to hit the daemon directly."""
    state: PlayerState = app.state.player_state
    if fresh:
        async with _daemon_errors():
            state.raw = await player.status()
    return state.snapshot()


@app.get("/health")
async def health(player: LibrespotConnection = Depends(get_player)):
    try:
        await player.status()
        daemon = "up"
    except LibrespotError:
        daemon = "down"
    return {"api": "up", "librespot": daemon}


@app.websocket("/ws")
async def ws_events(ws: WebSocket):
    """Push player events to the UI, including phone-driven changes."""
    await ws.accept()
    hub: Hub = app.state.hub
    await hub.add(ws)
    try:
        await ws.send_json({"type": "snapshot", **app.state.player_state.snapshot()})
        while True:
            await ws.receive_text()  # keepalive; inbound messages are ignored
    except WebSocketDisconnect:
        pass
    finally:
        await hub.drop(ws)
