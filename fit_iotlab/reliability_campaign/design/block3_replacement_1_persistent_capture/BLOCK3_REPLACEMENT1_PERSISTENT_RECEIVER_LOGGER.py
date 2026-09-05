

import os
import signal
import sys

import serial


if len(sys.argv) != 9:
    raise SystemExit(
        "usage: logger.py "
        "ROLE PHYSICAL APP EXP START END "
        "PERSISTENT_LOG LOCAL_MIRROR_LOG"
    )


ROLE = sys.argv[1]
PHYSICAL = int(sys.argv[2])
APP_ID = int(sys.argv[3])
EXPERIMENT = int(sys.argv[4])
SESSION_START = int(sys.argv[5])
SESSION_END = int(sys.argv[6])

PERSISTENT_LOG = sys.argv[7]
LOCAL_MIRROR_LOG = sys.argv[8]

PORT = "/dev/ttyA8_M3"
BAUD = 500000


if SESSION_START != 1950 or SESSION_END != 1999:
    raise SystemExit(
        "refusing unexpected session range: {}-{}".format(
            SESSION_START,
            SESSION_END,
        )
    )


if not PERSISTENT_LOG.startswith("/home/root/shared/"):
    raise SystemExit(
        "persistent log must be below /home/root/shared/"
    )


if PERSISTENT_LOG == LOCAL_MIRROR_LOG:
    raise SystemExit(
        "persistent and local mirror paths must differ"
    )


for path in (PERSISTENT_LOG, LOCAL_MIRROR_LOG):
    parent = os.path.dirname(path)

    if not parent:
        raise SystemExit(
            "log path has no parent directory: {}".format(path)
        )

    os.makedirs(parent, exist_ok=True)

    if os.path.exists(path):
        raise SystemExit(
            "refusing to overwrite existing evidence: {}".format(
                path
            )
        )


persistent = open(
    PERSISTENT_LOG,
    "x",
    encoding="utf-8",
    buffering=1,
    newline="\n",
)

local_mirror = open(
    LOCAL_MIRROR_LOG,
    "x",
    encoding="utf-8",
    buffering=1,
    newline="\n",
)


def durable_write(text):
    record = text + "\n"

    local_mirror.write(record)
    local_mirror.flush()
    os.fsync(local_mirror.fileno())

    persistent.write(record)
    persistent.flush()


    os.fsync(persistent.fileno())


header = (
    "HARMONIC_RELIABILITY_BLOCK3_REPLACEMENT1_PASSIVE_LOGGER_READY "
    "role={} "
    "physical_node={} "
    "application_id={} "
    "experiment={} "
    "session_range={}-{} "
    "port={} "
    "baud={} "
    "persistent_capture=true "
    "persistent_path={} "
    "local_mirror_path={}"
).format(
    ROLE,
    PHYSICAL,
    APP_ID,
    EXPERIMENT,
    SESSION_START,
    SESSION_END,
    PORT,
    BAUD,
    PERSISTENT_LOG,
    LOCAL_MIRROR_LOG,
)

durable_write(header)

print(
    "LOGGER_READY "
    "role={} "
    "physical_node={} "
    "persistent_capture=true".format(
        ROLE,
        PHYSICAL,
    ),
    flush=True,
)


stop_requested = False


def request_stop(signum, frame):
    del signum
    del frame

    global stop_requested
    stop_requested = True


signal.signal(signal.SIGTERM, request_stop)
signal.signal(signal.SIGINT, request_stop)


ser = serial.Serial(
    PORT,
    BAUD,
    timeout=0.25,
)


try:
    while not stop_requested:
        raw = ser.readline()

        if not raw:
            continue

        text = raw.decode(
            "utf-8",
            errors="replace",
        ).rstrip("\r\n")

        if text:
            durable_write(text)

finally:
    try:
        ser.close()
    finally:
        local_mirror.flush()
        persistent.flush()

        os.fsync(local_mirror.fileno())
        os.fsync(persistent.fileno())

        local_mirror.close()
        persistent.close()

    print(
        "LOGGER_STOPPED_CLEANLY "
        "role={} "
        "physical_node={}".format(
            ROLE,
            PHYSICAL,
        ),
        flush=True,
    )
