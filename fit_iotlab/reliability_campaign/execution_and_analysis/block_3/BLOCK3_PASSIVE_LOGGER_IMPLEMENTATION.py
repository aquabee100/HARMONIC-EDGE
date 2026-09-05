

import serial
import sys

if len(sys.argv) != 7:
    raise SystemExit(
        "usage: logger.py ROLE PHYSICAL APP EXP START END"
    )

ROLE = sys.argv[1]
PHYSICAL = int(sys.argv[2])
APP_ID = int(sys.argv[3])
EXPERIMENT = int(sys.argv[4])
SESSION_START = int(sys.argv[5])
SESSION_END = int(sys.argv[6])

PORT = "/dev/ttyA8_M3"
BAUD = 500000

print(
    "HARMONIC_RELIABILITY_BLOCK3_PASSIVE_LOGGER_READY "
    "role={} "
    "physical_node={} "
    "application_id={} "
    "experiment={} "
    "session_range={}-{} "
    "port={} "
    "baud={}".format(
        ROLE,
        PHYSICAL,
        APP_ID,
        EXPERIMENT,
        SESSION_START,
        SESSION_END,
        PORT,
        BAUD,
    ),
    flush=True,
)

ser = serial.Serial(
    PORT,
    BAUD,
    timeout=0.25,
)

try:
    while True:
        raw = ser.readline()

        if not raw:
            continue

        text = raw.decode(
            "utf-8",
            errors="replace",
        ).rstrip("\r\n")

        if text:
            print(
                text,
                flush=True,
            )

finally:
    ser.close()
