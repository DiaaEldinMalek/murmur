"""The three macOS permissions Murmur needs, and how to check and ask for each."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import Quartz
from ApplicationServices import AXIsProcessTrusted, AXIsProcessTrustedWithOptions
from AVFoundation import AVCaptureDevice, AVMediaTypeAudio

_MIC_AUTHORIZED = 3  # AVAuthorizationStatusAuthorized


@dataclass(frozen=True)
class Permission:
    name: str
    why: str
    granted: Callable[[], bool]
    request: Callable[[], None]
    settings_pane: str


def _microphone_granted() -> bool:
    return AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio) == _MIC_AUTHORIZED


def _request_microphone() -> None:
    AVCaptureDevice.requestAccessForMediaType_completionHandler_(AVMediaTypeAudio, lambda _ok: None)


def _request_accessibility() -> None:
    AXIsProcessTrustedWithOptions({"AXTrustedCheckOptionPrompt": True})


PERMISSIONS: tuple[Permission, ...] = (
    Permission(
        "Microphone",
        "to hear you",
        _microphone_granted,
        _request_microphone,
        "Privacy_Microphone",
    ),
    Permission(
        "Input Monitoring",
        "to notice the dictation key in any app",
        lambda: bool(Quartz.CGPreflightListenEventAccess()),
        lambda: Quartz.CGRequestListenEventAccess() and None,
        "Privacy_ListenEvent",
    ),
    Permission(
        "Accessibility",
        "to paste the text where your cursor is",
        lambda: bool(AXIsProcessTrusted()),
        _request_accessibility,
        "Privacy_Accessibility",
    ),
)


def missing() -> list[Permission]:
    return [p for p in PERMISSIONS if not p.granted()]


def settings_url(permission: Permission) -> str:
    return f"x-apple.systempreferences:com.apple.preference.security?{permission.settings_pane}"
