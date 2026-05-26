"""
Moore Finite State Machine - eDSL Interpreter

A Moore FSM is a finite automaton where outputs depend only on
the current state (not on inputs). This module provides:
  - An eDSL for defining Moore FSMs in Python
  - An interpreter that executes FSM descriptions step by step
  - Execution trace (state_history, event_history)
  - Visualization as GraphViz DOT and Markdown table
  - Input data validation via AOP decorators

Usage example:
    from moore_fsm import MooreFSM

    fsm = MooreFSM("traffic_light")
    fsm.add_state("red",    output="STOP",  initial=True)
    fsm.add_state("green",  output="GO")
    fsm.add_state("yellow", output="SLOW")
    fsm.add_transition("red",    "timer", "green")
    fsm.add_transition("green",  "timer", "yellow")
    fsm.add_transition("yellow", "timer", "red")

    result = fsm.run(["timer", "timer", "timer"])
    print(result.current_state)   # "red"
    print(result.outputs)         # ["STOP", "GO", "SLOW", "STOP"]
"""

import logging
import copy
from collections import namedtuple
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Named tuples for trace records
# ---------------------------------------------------------------------------

TransitionRecord = namedtuple(
    "TransitionRecord",
    "step event from_state to_state output"
)

StateRecord = namedtuple(
    "StateRecord",
    "step state output"
)

# ---------------------------------------------------------------------------
# AOP / Decorator utilities
# ---------------------------------------------------------------------------


def arg_type(*type_specs):
    """
    Decorator factory that validates positional argument types.

    Each element of type_specs is either:
      - a type (e.g. str, int, bool) -> applies to the matching argument
      - None -> skip validation for that argument

    Example::

        @arg_type(str, int)
        def foo(name, count):
            ...

    Note: argument index is 0-based, but ``self`` is skipped for methods.
    Raises TypeError on mismatch.
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            # args[0] is self for bound methods; start checking from args[1]
            offset = 1 if args and hasattr(args[0], '__dict__') else 0
            for idx, expected in enumerate(type_specs):
                if expected is None:
                    continue
                actual_idx = idx + offset
                if actual_idx < len(args):
                    val = args[actual_idx]
                    if not isinstance(val, expected):
                        raise TypeError(
                            "Argument {} of '{}' must be {}, got {}".format(
                                idx + 1,
                                func.__name__,
                                expected.__name__,
                                type(val).__name__,
                            )
                        )
            return func(*args, **kwargs)
        return wrapper
    return decorator


def arg_value(idx: int, validator: Callable[[Any], bool], msg: str = ""):
    """
    Decorator factory that validates a positional argument value.

    ``idx`` is 0-based, skipping ``self``.
    ``validator`` should return True when the value is acceptable.
    ``msg`` is the human-readable error description.

    Raises ValueError on mismatch.
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            offset = 1 if args and hasattr(args[0], '__dict__') else 0
            actual_idx = idx + offset
            if actual_idx < len(args):
                val = args[actual_idx]
                if not validator(val):
                    raise ValueError(
                        "Argument {} of '{}' failed validation: {}. "
                        "Got: {!r}".format(
                            idx + 1,
                            func.__name__,
                            msg or "invalid value",
                            val,
                        )
                    )
            return func(*args, **kwargs)
        return wrapper
    return decorator


def not_empty_str(idx: int):
    """Convenience decorator: argument at ``idx`` must be a non-empty str."""
    return arg_value(
        idx,
        lambda v: isinstance(v, str) and len(v.strip()) > 0,
        "must be a non-empty string"
    )


# ---------------------------------------------------------------------------
# Core domain objects
# ---------------------------------------------------------------------------


class State:
    """
    A single state in a Moore FSM.

    Attributes:
        name   : unique state identifier
        output : the output value emitted *in* this state
    """

    def __init__(self, name: str, output: Any = None):
        self.name = name
        self.output = output

    def __repr__(self) -> str:
        return "State({!r}, output={!r})".format(self.name, self.output)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, State):
            return NotImplemented
        return self.name == other.name and self.output == other.output

    def __hash__(self) -> int:
        return hash((self.name, self.output))


class Transition:
    """
    A single transition in a Moore FSM.

    Attributes:
        from_state : name of the origin state
        event      : input symbol / event name
        to_state   : name of the destination state
    """

    def __init__(self, from_state: str, event: str, to_state: str):
        self.from_state = from_state
        self.event = event
        self.to_state = to_state

    def __repr__(self) -> str:
        return "Transition({!r} --{!r}--> {!r})".format(
            self.from_state, self.event, self.to_state
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Transition):
            return NotImplemented
        return (
            self.from_state == other.from_state
            and self.event == other.event
            and self.to_state == other.to_state
        )

    def __hash__(self) -> int:
        return hash((self.from_state, self.event, self.to_state))


# ---------------------------------------------------------------------------
# Execution result
# ---------------------------------------------------------------------------


class FSMResult:
    """
    Execution result returned by :meth:`MooreFSM.run`.

    Attributes:
        current_state   : final state name after processing all events
        outputs         : list of outputs emitted at each step
                          (includes initial-state output as first element)
        state_history   : list of StateRecord (step, state, output)
        event_history   : list of TransitionRecord
    """

    def __init__(
        self,
        current_state: str,
        outputs: List[Any],
        state_history: List[StateRecord],
        event_history: List[TransitionRecord],
    ):
        self.current_state = current_state
        self.outputs = outputs
        self.state_history = state_history
        self.event_history = event_history

    def __repr__(self) -> str:
        return (
            "FSMResult(current_state={!r}, outputs={!r})".format(
                self.current_state, self.outputs
            )
        )


# ---------------------------------------------------------------------------
# Main MooreFSM class
# ---------------------------------------------------------------------------


class MooreFSM:
    """
    Moore Finite State Machine interpreter.

    Public API
    ----------
    add_state(name, output, initial)
        Register a state.
    add_transition(from_state, event, to_state)
        Register a transition.
    run(events, initial_state)
        Execute the FSM on a sequence of events.
    visualize_dot()
        Return a GraphViz DOT string.
    visualize_table()
        Return a Markdown-formatted transition table.
    """

    def __init__(self, name: str = "anonymous"):
        self.name: str = name
        self._states: Dict[str, State] = {}
        self._transitions: List[Transition] = []
        self._initial_state: Optional[str] = None
        # Transition lookup: {from_state: {event: to_state}}
        self._table: Dict[str, Dict[str, str]] = {}
        logger.debug("MooreFSM '%s' created", self.name)

    # ------------------------------------------------------------------
    # eDSL building blocks
    # ------------------------------------------------------------------

    @arg_type(str)
    @not_empty_str(0)
    def add_state(
        self,
        name: str,
        output: Any = None,
        initial: bool = False,
    ) -> "MooreFSM":
        """
        Add a state to the FSM.

        Parameters
        ----------
        name    : unique state name
        output  : output value emitted when the FSM is in this state
        initial : if True, mark as the initial/default state

        Returns self for method chaining.
        """
        if name in self._states:
            raise ValueError(
                "State {!r} already defined in FSM '{}'".format(
                    name, self.name
                )
            )
        state = State(name, output)
        self._states[name] = state
        self._table.setdefault(name, {})
        if initial:
            if self._initial_state is not None:
                raise ValueError(
                    "Initial state already set to {!r} in FSM '{}'".format(
                        self._initial_state, self.name
                    )
                )
            self._initial_state = name
        logger.debug(
            "State added: %r (output=%r, initial=%s)",
            name, output, initial
        )
        return self

    @arg_type(str, str, str)
    @not_empty_str(0)
    @not_empty_str(1)
    @not_empty_str(2)
    def add_transition(
        self,
        from_state: str,
        event: str,
        to_state: str,
    ) -> "MooreFSM":
        """
        Add a transition to the FSM.

        Parameters
        ----------
        from_state : origin state name
        event      : input event / symbol
        to_state   : destination state name

        Returns self for method chaining.
        """
        if from_state not in self._states:
            raise ValueError(
                "Unknown from_state {!r} in FSM '{}'".format(
                    from_state, self.name
                )
            )
        if to_state not in self._states:
            raise ValueError(
                "Unknown to_state {!r} in FSM '{}'".format(
                    to_state, self.name
                )
            )
        if event in self._table.get(from_state, {}):
            raise ValueError(
                "Transition ({!r}, {!r}) already defined in FSM '{}'".format(
                    from_state, event, self.name
                )
            )
        self._table[from_state][event] = to_state
        logger.debug(
            "Transition: %r --[%r]--> %r", from_state, event, to_state
        )
        return self

    # ------------------------------------------------------------------
    # Interpreter
    # ------------------------------------------------------------------

    def run(
        self,
        events: List[str],
        initial_state: Optional[str] = None,
    ) -> FSMResult:
        """
        Execute the FSM on a sequence of input events.

        Parameters
        ----------
        events        : list of event/symbol names
        initial_state : override the default initial state (optional)

        Returns
        -------
        FSMResult with trace information.

        Raises
        ------
        RuntimeError  : if no initial state is defined
        ValueError    : if an event is received in a state with no
                        matching transition (undefined transition)
        """
        start = initial_state or self._initial_state
        if start is None:
            raise RuntimeError(
                "No initial state defined for FSM '{}'".format(self.name)
            )
        if start not in self._states:
            raise ValueError(
                "Initial state {!r} not found in FSM '{}'".format(
                    start, self.name
                )
            )

        current = start
        state_history: List[StateRecord] = []
        event_history: List[TransitionRecord] = []
        outputs: List[Any] = []

        # Record initial state output
        init_output = self._states[current].output
        outputs.append(init_output)
        state_history.append(StateRecord(0, current, init_output))
        logger.info("FSM '%s' start: state=%r, output=%r",
                    self.name, current, init_output)

        for step, ev in enumerate(events, start=1):
            transitions = self._table.get(current, {})
            if ev not in transitions:
                msg = (
                    "Undefined transition: state={!r}, event={!r} "
                    "in FSM '{}'".format(current, ev, self.name)
                )
                logger.error(msg)
                raise ValueError(msg)

            next_state = transitions[ev]
            next_output = self._states[next_state].output

            rec = TransitionRecord(
                step=step,
                event=ev,
                from_state=current,
                to_state=next_state,
                output=next_output,
            )
            event_history.append(rec)
            current = next_state
            outputs.append(next_output)
            state_history.append(StateRecord(step, current, next_output))
            logger.info(
                "Step %d: event=%r -> state=%r, output=%r",
                step, ev, current, next_output
            )

        result = FSMResult(
            current_state=current,
            outputs=outputs,
            state_history=copy.copy(state_history),
            event_history=copy.copy(event_history),
        )
        logger.info(
            "FSM '%s' finished: final_state=%r", self.name, current
        )
        return result

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def visualize_dot(self) -> str:
        """
        Return a GraphViz DOT representation of the FSM.

        Example output::

            digraph traffic_light {
              rankdir=LR;
              __start__[shape=point];
              red[label="red\\nSTOP", shape=doublecircle];
              ...
              __start__ -> red;
              red -> green [label="timer"];
            }
        """
        lines = []
        lines.append("digraph {} {{".format(self.name))
        lines.append("  rankdir=LR;")
        lines.append("  __start__[shape=point];")

        for sname, state in self._states.items():
            is_init = sname == self._initial_state
            shape = "doublecircle" if is_init else "circle"
            label = "{}\\n{}".format(sname, state.output)
            lines.append(
                '  {}[label="{}", shape={}];'.format(sname, label, shape)
            )

        if self._initial_state:
            lines.append(
                "  __start__ -> {};".format(self._initial_state)
            )

        for from_state, evts in self._table.items():
            for event, to_state in evts.items():
                lines.append(
                    '  {} -> {} [label="{}"];'.format(
                        from_state, to_state, event
                    )
                )

        lines.append("}")
        return "\n".join(lines)

    def visualize_table(self) -> str:
        """
        Return a pretty Markdown table of the FSM transition function.

        Columns: State | Output | event_1 | event_2 | ...
        """
        all_events: List[str] = sorted(
            {ev for evts in self._table.values() for ev in evts}
        )

        # Header
        header = ["State", "Output"] + all_events
        sep = ["---"] * len(header)

        rows = [header, sep]
        for sname, state in self._states.items():
            row: List[str] = [sname, str(state.output)]
            for ev in all_events:
                dest = self._table.get(sname, {}).get(ev, "-")
                row.append(dest)
            rows.append(row)

        # Compute column widths
        widths = [
            max(len(rows[r][c]) for r in range(len(rows)))
            for c in range(len(header))
        ]

        def fmt_row(r: List[str]) -> str:
            return "| " + " | ".join(
                cell.ljust(widths[i]) for i, cell in enumerate(r)
            ) + " |"

        lines = [fmt_row(rows[0])]
        lines.append(
            "| " + " | ".join("-" * widths[i] for i in range(len(header)))
            + " |"
        )
        for row in rows[2:]:
            lines.append(fmt_row(row))

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def states(self) -> List[str]:
        """Return a list of all state names."""
        return list(self._states.keys())

    def events(self) -> List[str]:
        """Return a sorted list of all defined event symbols."""
        return sorted(
            {ev for evts in self._table.values() for ev in evts}
        )

    def __repr__(self) -> str:
        return "MooreFSM({!r}, states={}, transitions={})".format(
            self.name,
            len(self._states),
            sum(len(v) for v in self._table.values()),
        )
