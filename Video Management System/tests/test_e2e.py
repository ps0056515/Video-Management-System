import io

from starlette.testclient import TestClient

from app.main import app


def test_health():
    c = TestClient(app)
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ui():
    c = TestClient(app)
    r = c.get("/")
    assert r.status_code == 200
    assert b"Video Transcript Search" in r.content


def test_upload_with_transcript_and_query():
    c = TestClient(app)
    fake_mp4 = b"\x00\x00\x00\x20ftypmp42\x00\x00\x00\x00mp42isom"
    srt = b"""1
00:00:00,000 --> 00:00:02,000
Hello world.

2
00:00:02,000 --> 00:00:05,000
Binary search is fast.
"""

    up = c.post(
        "/videos",
        files={
            "file": ("a.mp4", io.BytesIO(fake_mp4), "video/mp4"),
            "transcript": ("a.srt", io.BytesIO(srt), "application/x-subrip"),
        },
    )
    assert up.status_code == 200
    vid = up.json()["video_id"]

    st = c.get(f"/videos/{vid}").json()
    assert st["status"] == "ready"

    q = c.post(f"/videos/{vid}/query", json={"question": "binary search"})
    assert q.status_code == 200
    data = q.json()
    assert data["scope"] == "answerable"
    assert len(data["references"]) >= 1

