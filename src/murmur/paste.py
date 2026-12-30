"""Put text into whatever app has focus: clipboard, Cmd+V, clipboard back."""

from __future__ import annotations

import threading
import time

import Quartz
from AppKit import NSPasteboard, NSPasteboardItem, NSPasteboardTypeString
from Foundation import NSData

_V_KEYCODE = 9
_RESTORE_AFTER_SECONDS = 0.6

# One clipboard entry: its data per type (text, image, file reference, ...).
Snapshot = list[dict[str, NSData]]

_lock = threading.Lock()
# What to put back, and the pasteboard change count our own write produced.
# Shared so that two pastes in quick succession restore the user's clipboard,
# not the first paste's text.
_saved: Snapshot | None = None
_our_change = -1


def read_clipboard() -> str | None:
    return NSPasteboard.generalPasteboard().stringForType_(NSPasteboardTypeString)


def write_clipboard(text: str) -> int:
    """Replace the clipboard with `text`; returns the pasteboard's new change count."""
    board = NSPasteboard.generalPasteboard()
    board.clearContents()
    board.setString_forType_(text, NSPasteboardTypeString)
    return int(board.changeCount())


def snapshot_clipboard() -> Snapshot:
    """Everything on the clipboard, whatever its type, so it can be put back."""
    snapshot: Snapshot = []
    for item in NSPasteboard.generalPasteboard().pasteboardItems() or []:
        entry: dict[str, NSData] = {}
        for kind in item.types():
            data = item.dataForType_(kind)
            if data is not None:
                entry[str(kind)] = data
        snapshot.append(entry)
    return snapshot


def restore_clipboard(snapshot: Snapshot) -> None:
    board = NSPasteboard.generalPasteboard()
    board.clearContents()
    items = []
    for entry in snapshot:
        item = NSPasteboardItem.alloc().init()
        for kind, data in entry.items():
            item.setData_forType_(data, kind)
        items.append(item)
    if items:
        board.writeObjects_(items)


def _press_command_v() -> None:
    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    for key_down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(source, _V_KEYCODE, key_down)
        # Set the flags outright so a still-held dictation key (Option) does
        # not turn this into Option+Cmd+V.
        Quartz.CGEventSetFlags(event, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(0.01)


def _restore_if_untouched() -> None:
    global _saved
    with _lock:
        board = NSPasteboard.generalPasteboard()
        # Only if nothing else has been copied since our write.
        if _saved is not None and int(board.changeCount()) == _our_change:
            restore_clipboard(_saved)
        _saved = None


def paste(text: str, restore: bool = True) -> None:
    """Paste `text` at the cursor. Needs the Accessibility permission."""
    global _saved, _our_change
    with _lock:
        board = NSPasteboard.generalPasteboard()
        ours_is_showing = _saved is not None and int(board.changeCount()) == _our_change
        if restore and not ours_is_showing:
            _saved = snapshot_clipboard()
        elif not restore:
            _saved = None
        _our_change = write_clipboard(text)
    time.sleep(0.05)  # let the pasteboard server see the change before the keystroke
    _press_command_v()
    if restore:
        timer = threading.Timer(_RESTORE_AFTER_SECONDS, _restore_if_untouched)
        timer.daemon = True
        timer.start()
