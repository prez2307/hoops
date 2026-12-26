"""Adding a game by its link."""
# ruff: noqa: F811

import io
import threading
from email.message import Message
from typing import Any

import pytest
from fastapi.testclient import TestClient

from film.api import links
from tests.test_api import World, clip, world  # noqa: F401 (fixtures)

LINK = "https://files.example.com/a/Game%201.mp4?key=secret"


class Answer(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200, **headers: str) -> None:
        super().__init__(data)
        self.status, self.url, self.headers = status, LINK, Message()
        for name, value in headers.items():
            self.headers[name.replace("_", "-")] = value


@pytest.fixture(autouse=True)
def names(monkeypatch: pytest.MonkeyPatch) -> None:
    def look(host: str, port: int, **_: Any) -> Any:
        address = {"localhost": "127.0.0.1", "router.example.com": "192.168.1.1"}.get(
            host, "8.8.8.8"
        )
        return [(0, 0, 0, "", (address, port))]

    monkeypatch.setattr(links.socket, "getaddrinfo", look)
    monkeypatch.setattr(links.time, "sleep", lambda _: None)


def wait(client: TestClient) -> list[Any]:
    for _ in range(500):
        found: list[Any] = client.get("/api/links").json()
        if not found or found[0]["error"]:
            return found
        threading.Event().wait(0.01)
    raise AssertionError("still going")


def test_a_link_becomes_a_game_even_when_the_connection_drops(
    world: World,
    clip: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = []

    def answer(url: str, start: int) -> Answer:
        asked.append(start)
        if start:
            return Answer(clip[start:], 206, Content_Type="video/mp4")
        return Answer(clip[:700], Content_Type="video/mp4", Content_Length=str(len(clip)))

    monkeypatch.setattr(links, "_open", answer)
    assert world.client.post("/api/links", json={"url": LINK}).status_code == 200
    assert wait(world.client) == []
    assert asked == [0, 700]
    [game] = world.client.get("/api/games").json()
    assert game["name"] == "Game 1.mp4"
    assert world.started == [game["id"]]
    # The same video from a new link is the same game.
    world.client.post("/api/links", json={"url": LINK + "2"})
    assert wait(world.client) == []
    assert len(world.client.get("/api/games").json()) == 1


def test_a_hudl_page_says_how_to_get_the_right_link(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def page(url: str, start: int) -> Answer:
        found = Answer(b"<html>", Content_Type="text/html; charset=utf-8")
        found.url = "https://www.hudl.com/login"
        return found

    monkeypatch.setattr(links, "_open", page)
    world.client.post("/api/links", json={"url": "https://www.hudl.com/video/3/1/2"})
    [failed] = wait(world.client)
    assert failed["error"] == links.HUDL_PAGE
    world.client.delete(f"/api/links/{failed['id']}")
    assert world.client.get("/api/links").json() == []
    assert not list((world.root / "data" / "uploads").iterdir())


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://example.com/a",
        "https://localhost/a",
        "hudl",
        "https://[x/",
        "https://router.example.com/a",
    ],
)
def test_only_the_open_internet(world: World, url: str) -> None:
    assert world.client.post("/api/links", json={"url": url}).status_code == 422
    with pytest.raises(links.Problem):  # and the same when a good link leads there
        links._Checked().redirect_request(
            links.urllib.request.Request(LINK), io.BytesIO(), 302, "", Message(), url
        )
