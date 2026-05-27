
# Group 4 - Lab 3 - Moore Finite State Machine eDSL

This project implements an **eDSL interpreter** for Moore Finite
State Machines in Python.

In a Moore FSM, each output value depends **only on the current
state**, not on the current input event. The eDSL lets users define
and execute FSM descriptions entirely inside plain Python.

## Project Structure

- `moore_fsm.py` - Moore FSM eDSL interpreter implementation
- `test_moore_fsm.py` - Unit tests and complex examples
- `README.md` - Project documentation

## Features

- **eDSL interface** - Define FSMs with `add_state` and
  `add_transition`; run them with `run(events)`
- **Moore semantics** - Outputs depend only on the current state,
  not on input events
- **Execution trace** - Full `state_history` and `event_history`
  after each `run()` call
- **Method chaining** - `add_state` and `add_transition` return
  `self` for fluent-style definitions
- **Visualization** - Export as GraphViz DOT (`visualize_dot`) or
  pretty Markdown table (`visualize_table`)
- **AOP input validation** - All public API methods are protected
  by `@arg_type`, `@arg_value`, and `@not_empty_str` decorators
- **Logging** - Every operation is logged via Python's standard
  `logging` module
- **Handles edge cases** - Duplicate states/transitions, undefined
  transitions, missing initial state all raise clear errors

## Design Notes

### Input Language

The eDSL embeds FSM construction naturally inside Python:

```python
from moore_fsm import MooreFSM

fsm = MooreFSM("toggle")
fsm.add_state("off", output=0, initial=True)
fsm.add_state("on",  output=1)
fsm.add_transition("off", "press", "on")
fsm.add_transition("on",  "press", "off")

result = fsm.run(["press", "press"])
print(result.outputs)        # [0, 1, 0]
print(result.current_state)  # "off"
```

No string evaluation (`eval`/`exec`) is ever used.

### Interpreter

On each step of `run(events)`, the interpreter:

1. Looks up the transition for `(current_state, event)` in the
   transition table `_table[state][event]`
1. Moves to the destination state
1. Records the new state output in `FSMResult.outputs`
1. Appends entries to `state_history` and `event_history`

The behaviour is delegated to the FSM definition itself following
the **delegation pattern** — no string-keyed function dispatch.

### Physical Time

The FSM is time-agnostic: it processes a discrete sequence of events
without knowledge of wall-clock time. For physical systems (e.g. a
traffic light), the caller supplies events at the correct real-world
intervals (`time.sleep`, hardware timer, asyncio). This separates
control logic from time management.

### AOP Input Validation

```python
@arg_type(str)       # argument must be a str
@not_empty_str(0)    # argument must be a non-empty string
def add_state(self, name, output=None, initial=False):
    ...
```

Violations raise `TypeError` or `ValueError` immediately, before
any FSM state is modified.

### Complex Example: Crossroad Traffic Light

```python
fsm = MooreFSM("crossroad_traffic_light")
fsm.add_state("ns_green",  output="NS_GO/EW_STOP",   initial=True)
fsm.add_state("ns_yellow", output="NS_SLOW/EW_STOP")
fsm.add_state("ew_green",  output="NS_STOP/EW_GO")
fsm.add_state("ew_yellow", output="NS_STOP/EW_SLOW")
fsm.add_transition("ns_green",  "timer", "ns_yellow")
fsm.add_transition("ns_yellow", "timer", "ew_green")
fsm.add_transition("ew_green",  "timer", "ew_yellow")
fsm.add_transition("ew_yellow", "timer", "ns_green")

result = fsm.run(["timer"] * 4)
# One full cycle back to ns_green
print(fsm.visualize_table())
```

Transition table output:

| State     | Output           | timer     |
| --------- | ---------------- | --------- |
| ns_green  | NS_GO/EW_STOP    | ns_yellow |
| ns_yellow | NS_SLOW/EW_STOP  | ew_green  |
| ew_green  | NS_STOP/EW_GO    | ew_yellow |
| ew_yellow | NS_STOP/EW_SLOW  | ns_green  |

## Contributors

- Liu Xuhan - Implementation
- Wang Qifan - Tests and documentation

## Changelog

- **2026-05-23** - Initial implementation of Moore FSM eDSL
  interpreter for CPO Lab 3 (variant 4)
