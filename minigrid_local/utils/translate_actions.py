from enum import IntEnum


class Actions(IntEnum):
    # Turn left, turn right, move forward
    left = 0
    right = 1
    forward = 2
    # Pick up an object
    pickup = 3
    # Drop an object
    drop = 4
    # Toggle/activate an object
    toggle = 5

    # Done completing task
    done = 6


def translate_action(action: Actions) -> str:
    if action == Actions.left:
        return "turn left"
    elif action == Actions.right:
        return "turn right"
    elif action == Actions.forward:
        return "move forward"
    elif action == Actions.pickup:
        return "pickup"
    elif action == Actions.drop:
        return "drop"
    elif action == Actions.toggle:
        return "toggle"
    elif action == Actions.done:
        return "done"
    else:
        raise ValueError(f"Unrecognized action: {action}")