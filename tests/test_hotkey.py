from murmur.hotkey import Action, Event, KeyMachine, State


def test_hold_starts_then_stops_on_release() -> None:
    machine = KeyMachine(tap_seconds=0.3)
    assert machine.handle(Event.PRESS, 0.0) is Action.START
    assert machine.handle(Event.RELEASE, 2.0) is Action.STOP
    assert machine.state is State.IDLE


def test_tap_locks_and_second_press_stops() -> None:
    machine = KeyMachine(tap_seconds=0.3)
    assert machine.handle(Event.PRESS, 0.0) is Action.START
    assert machine.handle(Event.RELEASE, 0.1) is None
    assert machine.state is State.LOCKED
    assert machine.handle(Event.PRESS, 5.0) is Action.STOP
    # the release that ends the stopping press does nothing
    assert machine.handle(Event.RELEASE, 5.1) is None
    assert machine.state is State.IDLE


def test_key_repeat_while_held_is_ignored() -> None:
    machine = KeyMachine()
    machine.handle(Event.PRESS, 0.0)
    assert machine.handle(Event.PRESS, 0.5) is None
    assert machine.state is State.HELD


def test_escape_cancels_only_while_recording() -> None:
    machine = KeyMachine()
    assert machine.handle(Event.CANCEL, 0.0) is None
    machine.handle(Event.PRESS, 1.0)
    assert machine.handle(Event.CANCEL, 1.5) is Action.CANCEL
    # key still physically down: its release must not stop or restart anything
    assert machine.handle(Event.RELEASE, 2.0) is None
    machine.handle(Event.PRESS, 3.0)
    machine.handle(Event.RELEASE, 3.1)
    assert machine.handle(Event.CANCEL, 4.0) is Action.CANCEL
    assert machine.state is State.IDLE


def test_reset_returns_to_idle() -> None:
    machine = KeyMachine()
    machine.handle(Event.PRESS, 0.0)
    machine.reset()
    assert machine.handle(Event.PRESS, 1.0) is Action.START
