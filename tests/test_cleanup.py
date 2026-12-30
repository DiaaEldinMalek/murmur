import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from murmur.cleanup import apply_replacements, clean, is_hallucination, llm_cleanup, rule_cleanup
from murmur.config import Config, LlmConfig


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Um, so I think, uh, we should ship it.", "So I think we should ship it."),
        ("We should, uh, move it. Um. Next, I think, um.", "We should move it. Next, I think."),
        ("Wait... um, really?", "Wait... really?"),
        ("I I think the the plan works", "I think the plan works"),
        ("I said that that was fine, very very good", "I said that that was fine, very very good"),
        ("hummus and umbrellas, ahmed", "Hummus and umbrellas, ahmed"),
        ("first point. new line second point", "First point.\nSecond point"),
        ("Dear team, new paragraph. thanks for coming", "Dear team\n\nThanks for coming"),
        ("hello ,  world  .", "Hello, world."),
        ("is it done? yes. good", "Is it done? Yes. Good"),
    ],
)
def test_rule_cleanup(raw: str, expected: str) -> None:
    assert rule_cleanup(raw) == expected


@pytest.mark.parametrize("text", ["", " Thank you. ", "you", "Thanks for watching!"])
def test_hallucinations_are_dropped(text: str) -> None:
    assert is_hallucination(text)
    assert clean(text, Config()) == ""


def test_real_short_sentences_are_not_hallucinations() -> None:
    assert not is_hallucination("Thank you, Sam.")


def test_replacements_match_whole_words_any_case() -> None:
    replacements = {"jason": "JSON", "c plus plus": "C++"}
    assert apply_replacements("Jason uses c plus plus, jasonic", replacements) == (
        "JSON uses C++, jasonic"
    )
    # backslashes in the replacement are literal, not regex groups
    assert apply_replacements("path", {"path": r"C:\1"}) == r"C:\1"


def test_cleanup_off_keeps_fillers_but_still_replaces() -> None:
    config = Config(cleanup=False, replacements={"jason": "JSON"})
    assert clean("um jason", config) == "um JSON"


class _Server:
    def __init__(self, reply: object, status: int = 200) -> None:
        seen: list[dict[str, object]] = []
        self.seen = seen

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers["Content-Length"])
                seen.append(json.loads(self.rfile.read(length)))
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *_args: object) -> None:
                pass

        self._http = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._http.serve_forever, daemon=True).start()
        self.config = LlmConfig(f"http://127.0.0.1:{self._http.server_port}/v1", "test", 2)

    def close(self) -> None:
        self._http.shutdown()


def _reply(content: object) -> dict[str, object]:
    return {"choices": [{"message": {"content": content}}]}


def test_llm_rewrite_is_used() -> None:
    server = _Server(_reply("Meet at six."))
    try:
        assert llm_cleanup("meet at five no six", server.config) == "Meet at six."
        assert server.seen[0]["model"] == "test"
    finally:
        server.close()


@pytest.mark.parametrize(
    "reply",
    [_reply(""), _reply(None), _reply("x" * 500), {"error": "nope"}, {"choices": []}],
)
def test_llm_bad_replies_fall_back_to_input(reply: dict[str, object]) -> None:
    server = _Server(reply)
    try:
        assert llm_cleanup("short text", server.config) == "short text"
    finally:
        server.close()


def test_llm_http_error_and_unreachable_fall_back() -> None:
    server = _Server({}, status=500)
    try:
        assert llm_cleanup("hello", server.config) == "hello"
    finally:
        server.close()
    assert llm_cleanup("hello", LlmConfig("http://127.0.0.1:9", "m", 1)) == "hello"
