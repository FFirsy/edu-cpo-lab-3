"""
Tests for the Moore FSM eDSL interpreter.

Test categories:
  1. Unit tests for State and Transition domain objects
  2. Simple FSM examples (toggle switch, binary counter)
  3. Complex example: crossroad traffic-light controller
  4. Visualization (DOT + Markdown table)
  5. AOP decorator tests (arg_type, arg_value, not_empty_str)
  6. Corner cases and error handling
"""

import logging
import pytest

from moore_fsm import (
    MooreFSM,
    State,
    Transition,
    StateRecord,
    arg_type,
    arg_value,
    not_empty_str,
)

logging.basicConfig(level=logging.DEBUG)


# ===========================================================================
# 1. Unit tests – State and Transition
# ===========================================================================


def test_state_creation():
    s = State("idle", output="IDLE")
    assert s.name == "idle"
    assert s.output == "IDLE"


def test_state_repr():
    s = State("on", output=1)
    assert "on" in repr(s)
    assert "1" in repr(s)


def test_state_equality():
    s1 = State("on", output=1)
    s2 = State("on", output=1)
    s3 = State("off", output=0)
    assert s1 == s2
    assert s1 != s3


def test_state_hash():
    s1 = State("on", output=1)
    s2 = State("on", output=1)
    assert hash(s1) == hash(s2)
    d = {s1: "value"}
    assert d[s2] == "value"


def test_transition_creation():
    t = Transition("idle", "start", "running")
    assert t.from_state == "idle"
    assert t.event == "start"
    assert t.to_state == "running"


def test_transition_repr():
    t = Transition("a", "go", "b")
    r = repr(t)
    assert "a" in r and "go" in r and "b" in r


def test_transition_equality():
    t1 = Transition("a", "e", "b")
    t2 = Transition("a", "e", "b")
    t3 = Transition("a", "e", "c")
    assert t1 == t2
    assert t1 != t3


# ===========================================================================
# 2. Simple FSM examples
# ===========================================================================


def _make_toggle() -> MooreFSM:
    """A toggle switch: off --(press)--> on --(press)--> off."""
    fsm = MooreFSM("toggle")
    fsm.add_state("off", output=0, initial=True)
    fsm.add_state("on", output=1)
    fsm.add_transition("off", "press", "on")
    fsm.add_transition("on", "press", "off")
    return fsm


def test_toggle_initial_output():
    """Initial output must come from the initial state."""
    fsm = _make_toggle()
    result = fsm.run([])
    assert result.current_state == "off"
    assert result.outputs == [0]


def test_toggle_single_press():
    fsm = _make_toggle()
    result = fsm.run(["press"])
    assert result.current_state == "on"
    assert result.outputs == [0, 1]


def test_toggle_double_press():
    fsm = _make_toggle()
    result = fsm.run(["press", "press"])
    assert result.current_state == "off"
    assert result.outputs == [0, 1, 0]


def test_toggle_state_history():
    fsm = _make_toggle()
    result = fsm.run(["press"])
    assert result.state_history == [
        StateRecord(0, "off", 0),
        StateRecord(1, "on", 1),
    ]


def test_toggle_event_history():
    fsm = _make_toggle()
    result = fsm.run(["press"])
    assert len(result.event_history) == 1
    rec = result.event_history[0]
    assert rec.event == "press"
    assert rec.from_state == "off"
    assert rec.to_state == "on"
    assert rec.output == 1


def test_toggle_repr():
    fsm = _make_toggle()
    r = repr(fsm)
    assert "toggle" in r
    assert "2" in r  # 2 states


def test_fsm_method_chaining():
    """add_state and add_transition return self for chaining."""
    fsm = MooreFSM("chain")
    result = (
        fsm
        .add_state("a", output="A", initial=True)
        .add_state("b", output="B")
        .add_transition("a", "go", "b")
    )
    assert result is fsm


def _make_binary_counter() -> MooreFSM:
    """
    2-bit binary counter cycling through 0 -> 1 -> 2 -> 3 -> 0.
    Event: 'tick'
    Output: integer value of the counter.
    """
    fsm = MooreFSM("binary_counter")
    fsm.add_state("s0", output=0, initial=True)
    fsm.add_state("s1", output=1)
    fsm.add_state("s2", output=2)
    fsm.add_state("s3", output=3)
    fsm.add_transition("s0", "tick", "s1")
    fsm.add_transition("s1", "tick", "s2")
    fsm.add_transition("s2", "tick", "s3")
    fsm.add_transition("s3", "tick", "s0")
    return fsm


def test_binary_counter_one_cycle():
    fsm = _make_binary_counter()
    result = fsm.run(["tick"] * 4)
    assert result.current_state == "s0"
    assert result.outputs == [0, 1, 2, 3, 0]


def test_binary_counter_partial():
    fsm = _make_binary_counter()
    result = fsm.run(["tick", "tick"])
    assert result.current_state == "s2"
    assert result.outputs[-1] == 2


def test_binary_counter_output_sequence():
    fsm = _make_binary_counter()
    result = fsm.run(["tick"] * 7)
    # 0,1,2,3,0,1,2,3
    assert result.outputs == [0, 1, 2, 3, 0, 1, 2, 3]


# ===========================================================================
# 3. Complex example – Crossroad traffic light controller
#
# States (with outputs):
#   ns_green   – North-South green,  E-W red     → output "NS_GO/EW_STOP"
#   ns_yellow  – North-South yellow, E-W red     → output "NS_SLOW/EW_STOP"
#   ew_green   – East-West green,    N-S red     → output "NS_STOP/EW_GO"
#   ew_yellow  – East-West yellow,   N-S red     → output "NS_STOP/EW_SLOW"
#
# Events: "timer" (clock tick advances the phase)
#
# Physical time note:
#   In a real deployment the event "timer" would be emitted by a hardware
#   timer interrupt.  The FSM itself is time-agnostic; the caller is
#   responsible for scheduling events at the correct wall-clock intervals.
#   This design cleanly separates the control logic from time management.
# ===========================================================================


def _make_traffic_light() -> MooreFSM:
    fsm = MooreFSM("crossroad_traffic_light")

    fsm.add_state("ns_green",  output="NS_GO/EW_STOP",   initial=True)
    fsm.add_state("ns_yellow", output="NS_SLOW/EW_STOP")
    fsm.add_state("ew_green",  output="NS_STOP/EW_GO")
    fsm.add_state("ew_yellow", output="NS_STOP/EW_SLOW")

    fsm.add_transition("ns_green",  "timer", "ns_yellow")
    fsm.add_transition("ns_yellow", "timer", "ew_green")
    fsm.add_transition("ew_green",  "timer", "ew_yellow")
    fsm.add_transition("ew_yellow", "timer", "ns_green")

    return fsm


def test_traffic_light_initial():
    fsm = _make_traffic_light()
    result = fsm.run([])
    assert result.current_state == "ns_green"
    assert result.outputs == ["NS_GO/EW_STOP"]


def test_traffic_light_one_full_cycle():
    fsm = _make_traffic_light()
    result = fsm.run(["timer"] * 4)
    assert result.current_state == "ns_green"
    assert result.outputs == [
        "NS_GO/EW_STOP",
        "NS_SLOW/EW_STOP",
        "NS_STOP/EW_GO",
        "NS_STOP/EW_SLOW",
        "NS_GO/EW_STOP",
    ]


def test_traffic_light_two_cycles():
    fsm = _make_traffic_light()
    result = fsm.run(["timer"] * 8)
    assert result.current_state == "ns_green"
    assert len(result.outputs) == 9  # initial + 8 steps


def test_traffic_light_state_names():
    fsm = _make_traffic_light()
    result = fsm.run(["timer"] * 4)
    state_names = [r.state for r in result.state_history]
    assert state_names == [
        "ns_green", "ns_yellow", "ew_green", "ew_yellow", "ns_green"
    ]


def test_traffic_light_event_history_length():
    fsm = _make_traffic_light()
    result = fsm.run(["timer"] * 6)
    assert len(result.event_history) == 6


def test_traffic_light_event_history_content():
    fsm = _make_traffic_light()
    result = fsm.run(["timer"])
    rec = result.event_history[0]
    assert rec.event == "timer"
    assert rec.from_state == "ns_green"
    assert rec.to_state == "ns_yellow"
    assert rec.output == "NS_SLOW/EW_STOP"


def test_traffic_light_override_initial():
    """run() accepts an explicit initial_state override."""
    fsm = _make_traffic_light()
    result = fsm.run(["timer"], initial_state="ew_green")
    assert result.current_state == "ew_yellow"
    assert result.outputs[0] == "NS_STOP/EW_GO"


def test_traffic_light_dot_visualization():
    fsm = _make_traffic_light()
    dot = fsm.visualize_dot()
    assert "digraph crossroad_traffic_light" in dot
    assert "ns_green" in dot
    assert "timer" in dot
    assert "__start__" in dot


def test_traffic_light_table_visualization():
    fsm = _make_traffic_light()
    table = fsm.visualize_table()
    assert "State" in table
    assert "Output" in table
    assert "timer" in table
    assert "ns_green" in table
    assert "ew_yellow" in table


# ===========================================================================
# 4. Visualization unit tests
# ===========================================================================


def test_dot_contains_all_states():
    fsm = _make_toggle()
    dot = fsm.visualize_dot()
    for s in fsm.states():
        assert s in dot


def test_dot_contains_all_transitions():
    fsm = _make_toggle()
    dot = fsm.visualize_dot()
    assert "press" in dot


def test_dot_initial_marker():
    fsm = _make_toggle()
    dot = fsm.visualize_dot()
    assert "__start__" in dot
    assert "doublecircle" in dot


def test_table_columns_match_events():
    fsm = _make_toggle()
    table = fsm.visualize_table()
    for ev in fsm.events():
        assert ev in table


def test_table_rows_match_states():
    fsm = _make_toggle()
    table = fsm.visualize_table()
    for s in fsm.states():
        assert s in table


# ===========================================================================
# 5. AOP decorator tests
# ===========================================================================


def test_arg_type_pass():
    @arg_type(str, int)
    def greet(name, count):
        return "{} x{}".format(name, count)

    assert greet("Alice", 3) == "Alice x3"


def test_arg_type_fail_str():
    @arg_type(str)
    def greet(name):
        return name

    with pytest.raises(TypeError):
        greet(123)


def test_arg_type_fail_int():
    @arg_type(None, int)
    def add(x, y):
        return x + y

    with pytest.raises(TypeError):
        add(1, "not_int")


def test_arg_type_skip_none():
    """None in type_specs means skip that position."""
    @arg_type(None, str)
    def fn(a, b):
        return b

    assert fn(42, "hello") == "hello"


def test_arg_value_pass():
    @arg_value(0, lambda v: v > 0, "must be positive")
    def fn(x):
        return x * 2

    assert fn(5) == 10


def test_arg_value_fail():
    @arg_value(0, lambda v: v > 0, "must be positive")
    def fn(x):
        return x

    with pytest.raises(ValueError, match="must be positive"):
        fn(-1)


def test_not_empty_str_pass():
    @not_empty_str(0)
    def fn(s):
        return s.upper()

    assert fn("hello") == "HELLO"


def test_not_empty_str_fail_empty():
    @not_empty_str(0)
    def fn(s):
        return s

    with pytest.raises(ValueError):
        fn("")


def test_not_empty_str_fail_blank():
    @not_empty_str(0)
    def fn(s):
        return s

    with pytest.raises(ValueError):
        fn("   ")


def test_arg_type_on_method():
    """Decorators should work correctly on instance methods (skip self)."""
    class Dummy:
        @arg_type(str)
        def set_name(self, name):
            self.name = name
            return self

    d = Dummy()
    d.set_name("Alice")
    assert d.name == "Alice"

    with pytest.raises(TypeError):
        d.set_name(99)


def test_add_state_validates_name_type():
    """add_state is decorated with @arg_type(str)."""
    fsm = MooreFSM("test")
    with pytest.raises(TypeError):
        fsm.add_state(123)  # type: ignore


def test_add_state_validates_name_empty():
    """add_state is decorated with @not_empty_str(0)."""
    fsm = MooreFSM("test")
    with pytest.raises(ValueError):
        fsm.add_state("")


def test_add_transition_validates_types():
    """add_transition is decorated with @arg_type(str, str, str)."""
    fsm = MooreFSM("test")
    fsm.add_state("a", initial=True)
    fsm.add_state("b")
    with pytest.raises(TypeError):
        fsm.add_transition("a", 42, "b")  # type: ignore


def test_add_transition_validates_empty_event():
    fsm = MooreFSM("test")
    fsm.add_state("a", initial=True)
    fsm.add_state("b")
    with pytest.raises(ValueError):
        fsm.add_transition("a", "", "b")


# ===========================================================================
# 6. Corner cases and error handling
# ===========================================================================


def test_no_initial_state_raises():
    fsm = MooreFSM("orphan")
    fsm.add_state("s1", output=0)
    with pytest.raises(RuntimeError, match="No initial state"):
        fsm.run([])


def test_duplicate_state_raises():
    fsm = MooreFSM("dup")
    fsm.add_state("a", initial=True)
    with pytest.raises(ValueError, match="already defined"):
        fsm.add_state("a")


def test_duplicate_initial_state_raises():
    fsm = MooreFSM("dup_init")
    fsm.add_state("a", initial=True)
    fsm.add_state("b")
    with pytest.raises(ValueError, match="Initial state already set"):
        fsm.add_state("c", initial=True)


def test_duplicate_transition_raises():
    fsm = MooreFSM("dup_trans")
    fsm.add_state("a", initial=True)
    fsm.add_state("b")
    fsm.add_transition("a", "go", "b")
    with pytest.raises(ValueError, match="already defined"):
        fsm.add_transition("a", "go", "b")


def test_transition_unknown_from_state():
    fsm = MooreFSM("uk_from")
    fsm.add_state("b")
    with pytest.raises(ValueError, match="Unknown from_state"):
        fsm.add_transition("nonexistent", "e", "b")


def test_transition_unknown_to_state():
    fsm = MooreFSM("uk_to")
    fsm.add_state("a", initial=True)
    with pytest.raises(ValueError, match="Unknown to_state"):
        fsm.add_transition("a", "e", "nonexistent")


def test_undefined_transition_during_run():
    fsm = _make_toggle()
    with pytest.raises(ValueError, match="Undefined transition"):
        fsm.run(["unknown_event"])


def test_override_initial_state_unknown():
    fsm = _make_toggle()
    with pytest.raises(ValueError, match="not found"):
        fsm.run([], initial_state="ghost")


def test_empty_fsm_states_events():
    fsm = MooreFSM("empty")
    assert fsm.states() == []
    assert fsm.events() == []


def test_single_state_no_transitions():
    """An FSM with a single absorbing state."""
    fsm = MooreFSM("single")
    fsm.add_state("idle", output="IDLE", initial=True)
    result = fsm.run([])
    assert result.current_state == "idle"
    assert result.outputs == ["IDLE"]


def test_none_output_state():
    """States are allowed to have None as output."""
    fsm = MooreFSM("none_out")
    fsm.add_state("s0", output=None, initial=True)
    fsm.add_state("s1", output=None)
    fsm.add_transition("s0", "go", "s1")
    result = fsm.run(["go"])
    assert result.outputs == [None, None]


def test_output_can_be_arbitrary_object():
    """Output can be any Python object."""
    fsm = MooreFSM("obj_out")
    fsm.add_state("a", output={"lights": "red"}, initial=True)
    fsm.add_state("b", output={"lights": "green"})
    fsm.add_transition("a", "go", "b")
    result = fsm.run(["go"])
    assert result.outputs[1] == {"lights": "green"}


def test_run_does_not_mutate_fsm():
    """Calling run() multiple times should give consistent results."""
    fsm = _make_toggle()
    r1 = fsm.run(["press", "press"])
    r2 = fsm.run(["press", "press"])
    assert r1.current_state == r2.current_state
    assert r1.outputs == r2.outputs


def test_history_independence():
    """State/event histories from different runs are independent objects."""
    fsm = _make_toggle()
    r1 = fsm.run(["press"])
    r2 = fsm.run(["press", "press"])
    assert len(r1.state_history) != len(r2.state_history)


def test_fsm_repr():
    fsm = _make_toggle()
    r = repr(fsm)
    assert "toggle" in r


def test_dot_no_transitions():
    fsm = MooreFSM("bare")
    fsm.add_state("only", output="X", initial=True)
    dot = fsm.visualize_dot()
    assert "digraph bare" in dot
    assert "only" in dot


def test_table_no_transitions():
    fsm = MooreFSM("bare")
    fsm.add_state("only", output="X", initial=True)
    table = fsm.visualize_table()
    assert "only" in table
    assert "X" in table
