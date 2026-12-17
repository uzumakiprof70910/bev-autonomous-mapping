"""Bench helper: list serial ports and probe camera indices. Not tested on real hardware."""
import sys

sys.path.insert(0, ".")
from communication.serial_manager import list_ports


def main():
    print("Serial ports:")
    for dev, desc, vid, pid in list_ports():
        print("  %s  %s  VID:PID=%s:%s" % (dev, desc, vid, pid))
    try:
        import cv2
    except ImportError:
        return
    print("Cameras (indices that open):")
    for i in range(8):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, f = cap.read()
            print("  index %d  frame %s" % (i, f.shape if ok else "no frame"))
        cap.release()


if __name__ == "__main__":
    main()
