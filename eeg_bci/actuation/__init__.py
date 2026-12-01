"""Translate an explicitly enabled state decision into game input."""
import os
import random
import time
from contextlib import ExitStack


class DirectInput:
    def __init__(self):
        if os.name != "nt":
            raise ValueError("DirectInput requires Windows")
        import pydirectinput
        self.device = pydirectinput

    def __call__(self, decision, duration=5):
        device = self.device
        with ExitStack() as held:
            def key_down(key):
                held.callback(device.keyUp, key)
                device.keyDown(key)

            def mouse_down(button):
                held.callback(device.mouseUp, button=button)
                device.mouseDown(button=button)

            if decision == 0:
                key_down("w")
                end = time.monotonic() + duration
                while time.monotonic() < end:
                    x, y = device.position()
                    device.moveTo(x + random.choice((150, -150)), y)
                    step = random.choice(("a", "d", "space"))
                    try:
                        device.keyDown(step)
                    finally:
                        device.keyUp(step)
            elif decision == 1:
                device.moveTo(device.position()[0], device.size()[1])
                mouse_down("left")
                time.sleep(duration)
            elif decision == 2:
                key_down("1")
                key_down("s")
                mouse_down("right")
                time.sleep(duration)
            elif decision == 3:
                time.sleep(duration)
