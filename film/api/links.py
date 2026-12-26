"""Adding a game by its link: the app fetches the video file itself.

Made for the download link Hudl emails to a coach, and good for any link to a video file. A page
that needs someone signed in is refused with the way to get a link that works.
"""

import hashlib
import ipaddress
import os
import shutil
import socket
import threading
import time
import urllib.request
from collections.abc import Callable
from email.message import Message
from http.client import HTTPException
from pathlib import Path
from typing import IO, Any
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel

_BLOCK = 1024 * 1024
_TIMEOUT_S = 30
_TRIES = 6  # in a row without a byte arriving
NO_ROOM = "There isn't enough free space on this computer."
NOT_A_FILE = "This link opens a web page, not a video file. Paste a link to the video file itself."
HUDL_PAGE = (
    "This link opens a page on Hudl, not the video file. A coach can get the right link: in "
    "Hudl, open Library, choose the game, then Download. Hudl emails a link. Paste that one."
)
GONE = "The link doesn't work any more. Get a new one and paste it here."


class Problem(Exception):
    """In words for the coach."""


class Fetch(BaseModel):
    id: int
    name: str
    received: int = 0
    size: int | None = None  # not every server says
    error: str | None = None


def check(url: str) -> None:
    """Only addresses on the open internet: a link must not reach this computer or its network."""
    try:
        parts = urlsplit(url)
        port = parts.port or 443
    except ValueError:
        raise Problem("That isn't a link. It should start with https://") from None
    if parts.scheme != "https" or not parts.hostname:
        raise Problem("That isn't a link we can open. It should start with https://")
    try:
        found = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise Problem("We can't find that website. Check the link and the internet.") from None
    # ponytail: the name is looked up again to connect, so a hostile name server could still answer
    # differently. Connect to the checked address before this runs on a shared server.
    if not all(ipaddress.ip_address(str(a[4][0]).split("%")[0]).is_global for a in found):
        raise Problem("That link points inside a private network, so it isn't opened.")


class _Checked(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, start: int) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (film room)"})
    if start:
        request.add_header("Range", f"bytes={start}-")
    return urllib.request.build_opener(_Checked).open(request, timeout=_TIMEOUT_S)


def _name(headers: Message, url: str) -> str:
    given = headers.get_filename() or unquote(urlsplit(url).path).rsplit("/", 1)[-1]
    return given.strip()[:255] or "Game from a link"


def download(url: str, part: Path, fetch: Fetch) -> str:
    """Saves the file at `part`, going on where a lost connection stopped. Returns its hash."""
    check(url)
    digest, tries = hashlib.sha256(), 0
    part.parent.mkdir(parents=True, exist_ok=True)
    with part.open("wb") as file:
        while True:
            try:
                with _open(url, fetch.received) as answer:
                    if answer.headers.get_content_type() in ("text/html", "application/xhtml+xml"):
                        host = urlsplit(answer.url).hostname or ""
                        raise Problem(
                            HUDL_PAGE
                            if host == "hudl.com" or host.endswith(".hudl.com")
                            else NOT_A_FILE
                        )
                    if fetch.received and answer.status != 206:  # it starts over, and so do we
                        file.seek(0)
                        file.truncate()
                        digest, fetch.received = hashlib.sha256(), 0
                    if not fetch.received:
                        fetch.name = _name(answer.headers, answer.url)
                        length = answer.headers.get("Content-Length")
                        fetch.size = int(length) if length and length.isdigit() else None
                        if shutil.disk_usage(part.parent).free < (fetch.size or 0):
                            raise Problem(NO_ROOM)
                    while block := answer.read(_BLOCK):
                        try:
                            file.write(block)
                        except OSError:
                            raise Problem(NO_ROOM) from None
                        digest.update(block)
                        fetch.received += len(block)
                        tries = 0
                if fetch.size is None or fetch.received >= fetch.size:
                    file.flush()
                    os.fsync(file.fileno())
                    return digest.hexdigest()
            except HTTPError as problem:
                if problem.code in (401, 403, 404, 410):
                    raise Problem(HUDL_PAGE if _hudl_page(url) else GONE) from None
            except (OSError, HTTPException):
                pass  # the connection was lost
            tries += 1
            if tries >= _TRIES:
                raise Problem("The download keeps stopping. Paste the link again to start over.")
            time.sleep(min(2.0**tries, 30.0))


def _hudl_page(url: str) -> bool:
    return urlsplit(url).hostname in ("hudl.com", "www.hudl.com", "app.hudl.com")


class Links:
    """The downloads under way, and the ones that didn't work until they are put away."""

    def __init__(self, folder: Path, done: Callable[[Path, str, str], None]) -> None:
        """done(file, its hash, its name) takes the file over, or raises Problem."""
        self._folder, self._done = folder, done
        self._all: dict[int, Fetch] = {}
        self._last = 0
        self._lock = threading.Lock()

    def add(self, url: str) -> Fetch:
        check(url)  # what is plainly wrong is said at once
        with self._lock:
            self._last += 1
            fetch = self._all[self._last] = Fetch(id=self._last, name="Game from a link")
        # ponytail: kept in memory. After a restart the coach pastes the link again.
        threading.Thread(target=self._work, args=(url, fetch), daemon=True).start()
        return fetch

    def _work(self, url: str, fetch: Fetch) -> None:
        part = self._folder / f"link-{os.getpid()}-{fetch.id}"
        try:
            digest = download(url, part, fetch)
            self._done(part, digest, fetch.name)
        except Problem as problem:
            fetch.error = str(problem)
        except Exception:
            fetch.error = "Something went wrong with this link."
            raise
        else:
            self.remove(fetch.id)
        finally:
            part.unlink(missing_ok=True)

    def all(self) -> list[Fetch]:
        with self._lock:
            return list(self._all.values())

    def remove(self, fetch_id: int) -> None:
        """Puts away one that has ended."""
        with self._lock:
            self._all.pop(fetch_id, None)
