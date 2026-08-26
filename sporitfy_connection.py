"""Metadata plane: Spotify Web API client.

Search, track and playlist metadata only. The Web API cannot deliver audio --
that is go-librespot's job (see librespot_connection.py). The two planes have
separate credentials and separate lifecycles.

Uses the client-credentials flow, which needs no user login and is exactly
enough for search and metadata. It cannot read a user's private library; that
would require the full authorization-code flow with a logged-in user.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
from typing import Any, Iterable, Sequence

import httpx
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

TOKEN_URL = "https://accounts.spotify.com/api/token"
API_BASE = "https://api.spotify.com/v1"
DEFAULT_MARKET = os.getenv("SPOTIFY_MARKET", "NL")


class SpotifyAuthError(RuntimeError):
    """Credentials are missing or Spotify refused them."""


class SpotifyConnection:
    """Async Spotify Web API client with a self-managing app token."""

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        *,
        market: str = DEFAULT_MARKET,
        timeout: float = 10.0,
    ):
        self.client_id = client_id or os.getenv("CLIENT_ID")
        self.client_secret = client_secret or os.getenv("CLIENT_SECRET")
        if not self.client_id or not self.client_secret:
            raise SpotifyAuthError(
                "CLIENT_ID / CLIENT_SECRET not found. .env must use KEY=value with "
                "no spaces or colons, e.g.\n"
                "    CLIENT_ID=e735cff7b25c4294b3b3d12be2a4b5b7\n"
                "    CLIENT_SECRET=..."
            )
        self.market = market
        self._timeout = timeout
        self._http = httpx.AsyncClient(base_url=API_BASE, timeout=timeout)
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._http.aclose()

    # ---- auth ------------------------------------------------------------

    async def _ensure_token(self) -> str:
        if self._token and time.monotonic() < self._expires_at:
            return self._token

        async with self._lock:
            # Another coroutine may have refreshed while we waited.
            if self._token and time.monotonic() < self._expires_at:
                return self._token

            basic = base64.b64encode(
                f"{self.client_id}:{self.client_secret}".encode()
            ).decode()
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                r = await client.post(
                    TOKEN_URL,
                    data={"grant_type": "client_credentials"},
                    headers={"Authorization": f"Basic {basic}"},
                )
            if r.status_code != 200:
                raise SpotifyAuthError(
                    f"token request failed ({r.status_code}): {r.text.strip()}"
                )
            payload = r.json()
            self._token = payload["access_token"]
            # Refresh a minute early so in-flight requests never race expiry.
            self._expires_at = time.monotonic() + payload.get("expires_in", 3600) - 60
            log.info("spotify app token refreshed")
            return self._token

    def invalidate_token(self) -> None:
        self._token = None
        self._expires_at = 0.0

    async def _get(self, path: str, params: dict | None = None) -> dict:
        for attempt in range(3):
            token = await self._ensure_token()
            r = await self._http.get(
                path, params=params, headers={"Authorization": f"Bearer {token}"}
            )

            if r.status_code == 401:
                # Token revoked or rotated early; drop it and retry once.
                self.invalidate_token()
                continue

            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", 1))
                log.warning("rate limited by Spotify, sleeping %.0fs", wait)
                await asyncio.sleep(wait)
                continue

            r.raise_for_status()
            return r.json()

        raise SpotifyAuthError(f"giving up on {path} after 3 attempts")

    # ---- shaping ---------------------------------------------------------

    @staticmethod
    def _image(images: Sequence[dict] | None) -> str | None:
        if not images:
            return None
        return images[0].get("url")

    @classmethod
    def _track(cls, t: dict) -> dict:
        album = t.get("album") or {}
        return {
            "uri": t.get("uri"),
            "id": t.get("id"),
            "name": t.get("name"),
            "artists": [a["name"] for a in t.get("artists", [])],
            "album": album.get("name"),
            "duration_ms": t.get("duration_ms"),
            "image": cls._image(album.get("images")),
        }

    @classmethod
    def _album(cls, a: dict) -> dict:
        return {
            "uri": a.get("uri"),
            "id": a.get("id"),
            "name": a.get("name"),
            "artists": [x["name"] for x in a.get("artists", [])],
            "image": cls._image(a.get("images")),
        }

    @classmethod
    def _artist(cls, a: dict) -> dict:
        return {
            "uri": a.get("uri"),
            "id": a.get("id"),
            "name": a.get("name"),
            "image": cls._image(a.get("images")),
        }

    @classmethod
    def _playlist(cls, p: dict) -> dict:
        return {
            "uri": p.get("uri"),
            "id": p.get("id"),
            "name": p.get("name"),
            "owner": (p.get("owner") or {}).get("display_name"),
            "tracks": (p.get("tracks") or {}).get("total"),
            "image": cls._image(p.get("images")),
        }

    # ---- public API ------------------------------------------------------

    async def search_music(
        self,
        search_term: str,
        types: Iterable[str] = ("track",),
        limit: int = 20,
    ) -> dict[str, list[dict]]:
        """Search Spotify and return results flattened for a device UI.

        Every returned item carries a `uri`, which is exactly what
        LibrespotConnection.play() expects -- that URI is the join between the
        two planes.
        """
        types = list(types)
        data = await self._get(
            "/search",
            {
                "q": search_term,
                "type": ",".join(types),
                "limit": max(1, min(50, limit)),
                "market": self.market,
            },
        )

        shapers = {
            "track": ("tracks", self._track),
            "album": ("albums", self._album),
            "artist": ("artists", self._artist),
            "playlist": ("playlists", self._playlist),
        }

        out: dict[str, list[dict]] = {}
        for kind in types:
            key, shape = shapers.get(kind, (None, None))
            if not key:
                continue
            items = (data.get(key) or {}).get("items") or []
            # Spotify occasionally returns nulls in playlist results.
            out[kind] = [shape(i) for i in items if i]
        return out

    async def get_track(self, track_id: str) -> dict:
        return self._track(await self._get(f"/tracks/{track_id}", {"market": self.market}))

    async def get_playlist_tracks(self, playlist_id: str, limit: int = 100) -> list[dict]:
        data = await self._get(
            f"/playlists/{playlist_id}/tracks",
            {"limit": max(1, min(100, limit)), "market": self.market},
        )
        return [
            self._track(item["track"])
            for item in data.get("items", [])
            if item and item.get("track")
        ]

    async def enrich(self, uri: str | None) -> dict[str, Any] | None:
        """Look up full metadata for a URI reported by the daemon.

        go-librespot's events name the track but carry no artwork, so the UI
        needs this to render a now-playing screen.
        """
        if not uri or not uri.startswith("spotify:track:"):
            return None
        try:
            return await self.get_track(uri.rsplit(":", 1)[-1])
        except Exception as exc:
            log.warning("metadata lookup failed for %s: %s", uri, exc)
            return None
