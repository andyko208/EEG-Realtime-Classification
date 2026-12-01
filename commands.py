"""Compatibility functions for the original Windows Minecraft controls."""
from eeg_bci.actuation import DirectInput


def curr_cur():
    print("Current cursor x: {} y: {}".format(*DirectInput().device.position()))


def wandering(dur=10):
    DirectInput()(0, dur)


def mining(dur=5):
    DirectInput()(1, dur)


def building(dur=5):
    DirectInput()(2, dur)


def stationary(dur=5):
    DirectInput()(3, dur)


def main():
    import time
    import winsound

    time.sleep(2)
    winsound.Beep(440, 1000)
    print(f"Size of the window: {DirectInput().device.size()}")
    curr_cur()
    winsound.Beep(440, 1000)


if __name__ == "__main__":
    main()
