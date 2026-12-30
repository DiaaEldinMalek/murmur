# Murmur

Local, open source voice dictation for macOS. Hold a key, speak, let go: the
text appears wherever your cursor is. Speech recognition runs on your Mac's GPU
with [MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper);
no audio or text leaves the machine, and after the first model download it
works offline.

Needs an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/).

## Run

```sh
uv sync
uv run murmur          # menu bar app; shows "m" in the menu bar
uv run murmur doctor   # config, microphones, permissions
```

The first start downloads the speech model (about 480 MB). macOS asks for three
permissions, which go to the app you launch Murmur from (your terminal):

| Permission       | Why                                    |
| ---------------- | -------------------------------------- |
| Microphone       | to hear you                            |
| Input Monitoring | to notice the dictation key in any app |
| Accessibility    | to paste the text at your cursor       |

Restart Murmur after granting them.

## Use

- **Hold right Option** and talk; release to paste.
- **Tap right Option** to keep recording hands-free; tap again to finish.
- **Esc** while recording throws it away.
- Text is typed phrase by phrase: each time you pause for about a second, what
  you just said appears, while you keep dictating. Set `streaming = false` to
  get everything at once when you finish.
- Wait for the "tink" before speaking: the microphone takes about 0.4 s to open.
- Say "new line" or "new paragraph" for breaks.

The menu bar shows `m` when ready, `● m` while listening, `m…` while
transcribing or loading, and `m!` on an error (open the menu to read it).

## Settings

`~/.config/murmur/config.toml` is created on first run with every option
commented: dictation key, model, language, microphone, vocabulary hints,
word replacements, and an optional rewrite by a local LLM (Ollama, LM Studio or
anything else with an OpenAI-style `/chat/completions` endpoint).

Measured on an M4 MacBook Air, time from releasing the key to text:

| Model                                  | Time  | Size   |
| -------------------------------------- | ----- | ------ |
| `mlx-community/whisper-base-mlx`       | 0.4 s | 140 MB |
| `mlx-community/whisper-small-mlx`      | 1.4 s | 480 MB |
| `mlx-community/whisper-large-v3-turbo` | 5.8 s | 1.6 GB |

Languages: leave `language = ""` to detect the language of each phrase, which
is what lets you switch between, say, Arabic and English from one phrase to the
next (not inside a phrase). For anything but clear English the large model is
noticeably more accurate and noticeably slower.

Arabic and other right-to-left text is pasted correctly; most terminals draw
it left to right, so the log lines Murmur prints can look reversed there.

Dictations are logged to `~/.local/share/murmur/history.jsonl` (set
`history = false` to stop).

## How it works

```
key down -> microphone (16 kHz mono) -> phrase at each pause -> MLX Whisper -> cleanup -> clipboard + Cmd+V
```

| File             | Job                                                         |
| ---------------- | ----------------------------------------------------------- |
| `hotkey.py`      | global key listener and the hold / tap-to-lock state machine |
| `audio.py`       | microphone capture, cutting phrases at pauses, silence check |
| `transcribe.py`  | MLX Whisper, offline model resolution                       |
| `cleanup.py`     | filler and stutter removal, spoken breaks, replacements, LLM |
| `paste.py`       | paste at the cursor, then put the clipboard back            |
| `app.py`         | menu bar app and the threads that tie it together           |

## Develop

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run pyright
```

## License

MIT
