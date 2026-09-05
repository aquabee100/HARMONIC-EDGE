

import argparse
import csv
import json
import os
from pathlib import Path
import serial
import sys
import time


EXPERIMENT_ID = 448559

BLOCK_ID = 1

FIRST_SESSION = 1800
LAST_SESSION = 1849

SESSIONS = list(
    range(
        FIRST_SESSION,
        LAST_SESSION + 1
    )
)

TRIAL_COUNT = 50

PORT = "/dev/ttyA8_M3"
BAUD = 500000

INTER_TRIAL_GAP_SECONDS = 2.0




POST_BLOCK_CAPTURE_SECONDS = 5.0

SOURCE_JSON_TIMEOUT_SECONDS = 4.0

COMMAND_PREFIX = "inject_multihop_17_4_8"

EXPECTED_PACKET = {
    "harmonic_multihop_source": "inject",
    "ok": True,
    "global_packet_row": 509,
    "task": 5,
    "type": 1,
    "component": 1,
    "sequence": 0,
    "packet_count": 9,
    "hop_index": 0,
    "hop_count": 2,
    "route_start": 17,
    "route_end": 8,
    "next_receiver": 4,
    "useful_len": 88,
    "broadcast": True,
    "retry": False,
    "frames_emitted": 1,
}


def fsync_text(f):
    f.flush()
    os.fsync(f.fileno())


def validate_source(obj, session):

    errors = []

    for key, expected in EXPECTED_PACKET.items():

        actual = obj.get(key)

        if actual != expected:
            errors.append(
                "{} expected={!r} actual={!r}".format(
                    key,
                    expected,
                    actual,
                )
            )

    if obj.get("session") != session:
        errors.append(
            "session expected={} actual={!r}".format(
                session,
                obj.get("session"),
            )
        )

    return errors


def write_guard_start(path, session, command):

    with path.open(
        "x",
        encoding="utf-8"
    ) as f:

        f.write(
            "HARMONIC_RELIABILITY_V1_BLOCK1_TRIAL_GUARD\n"
        )

        f.write(
            "experiment_id={}\n".format(
                EXPERIMENT_ID
            )
        )

        f.write(
            "block_id={}\n".format(
                BLOCK_ID
            )
        )

        f.write(
            "session_id={}\n".format(
                session
            )
        )

        f.write(
            "command={}\n".format(
                command
            )
        )

        f.write(
            "application_retry=false\n"
        )

        f.write(
            "status=ARMED_BEFORE_SINGLE_WRITE\n"
        )

        fsync_text(f)


def append_guard(path, **fields):

    with path.open(
        "a",
        encoding="utf-8"
    ) as f:

        for key, value in fields.items():
            f.write(
                "{}={}\n".format(
                    key,
                    value
                )
            )

        fsync_text(f)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source-log",
        required=True
    )

    parser.add_argument(
        "--ledger",
        required=True
    )

    parser.add_argument(
        "--guard-dir",
        required=True
    )

    args = parser.parse_args()

    source_log = Path(args.source_log)
    ledger_path = Path(args.ledger)
    guard_dir = Path(args.guard_dir)

    assert len(SESSIONS) == TRIAL_COUNT
    assert SESSIONS == list(range(1800, 1850))

    if source_log.exists():
        raise SystemExit(
            "SOURCE_LOG_ALREADY_EXISTS"
        )

    if ledger_path.exists():
        raise SystemExit(
            "LEDGER_ALREADY_EXISTS"
        )

    guard_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    existing_guards = list(
        guard_dir.glob(
            "session_*.guard"
        )
    )

    if existing_guards:
        raise SystemExit(
            "EXISTING_SESSION_GUARDS_PRESENT"
        )

    ser = serial.Serial(
        port=PORT,
        baudrate=BAUD,
        timeout=0.20,
        write_timeout=2,
        rtscts=False,
        dsrdtr=False,
    )



    ser.reset_input_buffer()

    ledger_fields = [
        "trial_in_block",
        "session_id",
        "command_bytes",
        "serial_write_return",
        "host_unix_ns_before_write",
        "host_unix_ns_after_write",
        "source_json_confirmed",
        "frames_emitted",
        "next_receiver",
        "application_retry",
        "source_validation",
        "wire_crc16",
        "submit_t_us",
        "submit_done_t_us",
    ]

    with source_log.open(
        "x",
        encoding="utf-8",
        buffering=1
    ) as log, ledger_path.open(
        "x",
        newline="",
        encoding="utf-8"
    ) as ledger_file:

        writer = csv.DictWriter(
            ledger_file,
            fieldnames=ledger_fields
        )

        writer.writeheader()
        ledger_file.flush()
        os.fsync(
            ledger_file.fileno()
        )

        log.write(
            "HARMONIC_RELIABILITY_V1_BLOCK1_SOURCE_LOG\n"
        )

        log.write(
            "experiment_id=448559\n"
        )

        log.write(
            "block_id=1\n"
        )

        log.write(
            "session_range=1800-1849\n"
        )

        log.write(
            "planned_trials=50\n"
        )

        log.write(
            "inter_trial_gap_seconds=2.0\n"
        )

        log.write(
            "post_block_capture_seconds=5.0\n"
        )

        log.write(
            "application_retry=false\n"
        )

        log.write(
            "source_serial_write_count_per_session=1\n"
        )

        fsync_text(log)

        for trial_index, session in enumerate(
            SESSIONS,
            start=1
        ):

            command = (
                "{} {}\n".format(
                    COMMAND_PREFIX,
                    session
                )
            )

            command_bytes = command.encode(
                "ascii"
            )



            if len(command_bytes) != 28:
                raise SystemExit(
                    "UNEXPECTED_COMMAND_LENGTH "
                    "session={} bytes={}".format(
                        session,
                        len(command_bytes)
                    )
                )

            guard = (
                guard_dir /
                "session_{}.guard".format(
                    session
                )
            )

            write_guard_start(
                guard,
                session,
                command.rstrip("\n")
            )

            before_ns = time.time_ns()

            print(
                "TRIAL={} SESSION={} "
                "SOURCE_WRITE_ABOUT_TO_EXECUTE=true".format(
                    trial_index,
                    session
                ),
                flush=True
            )

            n = ser.write(
                command_bytes
            )

            ser.flush()

            after_ns = time.time_ns()

            append_guard(
                guard,
                host_unix_ns_before_write=before_ns,
                serial_write_return=n,
                host_unix_ns_after_write=after_ns,
                status="SINGLE_WRITE_COMPLETED",
            )

            log.write(
                "TRIAL={} SESSION={} "
                "HOST_UNIX_NS_BEFORE_WRITE={} "
                "SERIAL_WRITE_RETURN={} "
                "HOST_UNIX_NS_AFTER_WRITE={}\n".format(
                    trial_index,
                    session,
                    before_ns,
                    n,
                    after_ns,
                )
            )

            fsync_text(log)

            if n != len(command_bytes):

                append_guard(
                    guard,
                    status="WRITE_LENGTH_FAIL_AFTER_WRITE"
                )

                print(
                    "SESSION={} "
                    "INSTRUMENTATION_FAILURE="
                    "WRITE_LENGTH".format(
                        session
                    ),
                    flush=True
                )

                print(
                    "DO_NOT_REPEAT_SESSION_{}=true".format(
                        session
                    ),
                    flush=True
                )

                raise SystemExit(2)

            deadline = (
                time.monotonic()
                + SOURCE_JSON_TIMEOUT_SECONDS
            )

            source = None

            while (
                time.monotonic()
                < deadline
            ):

                raw = ser.readline()

                if not raw:
                    continue

                line = raw.decode(
                    "utf-8",
                    errors="replace"
                ).rstrip("\r\n")

                log.write(
                    "SERIAL session={} {}\n".format(
                        session,
                        line
                    )
                )

                fsync_text(log)

                print(
                    line,
                    flush=True
                )

                try:
                    obj = json.loads(
                        line
                    )
                except Exception:
                    continue

                if (
                    obj.get(
                        "harmonic_multihop_source"
                    )
                    == "inject"
                    and obj.get(
                        "session"
                    )
                    == session
                ):
                    source = obj
                    break

            if source is None:

                append_guard(
                    guard,
                    source_json_confirmed="false",
                    status="SOURCE_EVIDENCE_INDETERMINATE"
                )

                writer.writerow({
                    "trial_in_block": trial_index,
                    "session_id": session,
                    "command_bytes": len(command_bytes),
                    "serial_write_return": n,
                    "host_unix_ns_before_write": before_ns,
                    "host_unix_ns_after_write": after_ns,
                    "source_json_confirmed": "false",
                    "frames_emitted": "",
                    "next_receiver": "",
                    "application_retry": "false",
                    "source_validation": "INDETERMINATE",
                    "wire_crc16": "",
                    "submit_t_us": "",
                    "submit_done_t_us": "",
                })

                ledger_file.flush()
                os.fsync(
                    ledger_file.fileno()
                )

                print(
                    "SESSION={} "
                    "SOURCE_JSON_FOUND=false".format(
                        session
                    ),
                    flush=True
                )

                print(
                    "BLOCK_ABORT="
                    "INSTRUMENTATION_INDETERMINATE",
                    flush=True
                )

                print(
                    "DO_NOT_REPEAT_SESSION_{}=true".format(
                        session
                    ),
                    flush=True
                )

                raise SystemExit(3)

            errors = validate_source(
                source,
                session
            )

            if errors:

                for error in errors:
                    print(
                        "SESSION={} "
                        "SOURCE_FIELD_MISMATCH={}".format(
                            session,
                            error
                        ),
                        flush=True
                    )

                append_guard(
                    guard,
                    source_json_confirmed="true",
                    source_validation="FAIL",
                    status="SOURCE_VALIDATION_FAIL_AFTER_WRITE"
                )

                writer.writerow({
                    "trial_in_block": trial_index,
                    "session_id": session,
                    "command_bytes": len(command_bytes),
                    "serial_write_return": n,
                    "host_unix_ns_before_write": before_ns,
                    "host_unix_ns_after_write": after_ns,
                    "source_json_confirmed": "true",
                    "frames_emitted": source.get(
                        "frames_emitted",
                        ""
                    ),
                    "next_receiver": source.get(
                        "next_receiver",
                        ""
                    ),
                    "application_retry": source.get(
                        "retry",
                        ""
                    ),
                    "source_validation": "FAIL",
                    "wire_crc16": source.get(
                        "wire_crc16",
                        ""
                    ),
                    "submit_t_us": source.get(
                        "submit_t_us",
                        ""
                    ),
                    "submit_done_t_us": source.get(
                        "submit_done_t_us",
                        ""
                    ),
                })

                ledger_file.flush()
                os.fsync(
                    ledger_file.fileno()
                )

                print(
                    "BLOCK_ABORT="
                    "SOURCE_VALIDATION_FAILURE",
                    flush=True
                )

                print(
                    "DO_NOT_REPEAT_SESSION_{}=true".format(
                        session
                    ),
                    flush=True
                )

                raise SystemExit(4)

            append_guard(
                guard,
                source_json_confirmed="true",
                frames_emitted=1,
                next_receiver=4,
                application_retry="false",
                source_validation="PASS",
                wire_crc16=source.get(
                    "wire_crc16"
                ),
                status="SOURCE_SUBMISSION_CONFIRMED",
            )

            writer.writerow({
                "trial_in_block": trial_index,
                "session_id": session,
                "command_bytes": len(command_bytes),
                "serial_write_return": n,
                "host_unix_ns_before_write": before_ns,
                "host_unix_ns_after_write": after_ns,
                "source_json_confirmed": "true",
                "frames_emitted": 1,
                "next_receiver": 4,
                "application_retry": "false",
                "source_validation": "PASS",
                "wire_crc16": source.get(
                    "wire_crc16",
                    ""
                ),
                "submit_t_us": source.get(
                    "submit_t_us",
                    ""
                ),
                "submit_done_t_us": source.get(
                    "submit_done_t_us",
                    ""
                ),
            })

            ledger_file.flush()
            os.fsync(
                ledger_file.fileno()
            )

            print(
                "TRIAL={} SESSION={} "
                "SOURCE_VALIDATION=PASS "
                "FRAMES_EMITTED=1 "
                "NEXT_RECEIVER=4 "
                "APPLICATION_RETRY=false".format(
                    trial_index,
                    session
                ),
                flush=True
            )


            print(
                "DO_NOT_REPEAT_SESSION_{}=true".format(
                    session
                ),
                flush=True
            )


            if trial_index < TRIAL_COUNT:
                time.sleep(
                    INTER_TRIAL_GAP_SECONDS
                )

        print(
            "ALL_50_SOURCE_SUBMISSIONS_CONFIRMED=true",
            flush=True
        )

        print(
            "POST_BLOCK_CAPTURE_SECONDS={}".format(
                POST_BLOCK_CAPTURE_SECONDS
            ),
            flush=True
        )

        time.sleep(
            POST_BLOCK_CAPTURE_SECONDS
        )

        log.write(
            "ALL_50_SOURCE_SUBMISSIONS_CONFIRMED=true\n"
        )

        log.write(
            "POST_BLOCK_CAPTURE_COMPLETE=true\n"
        )

        fsync_text(log)

    ser.close()

    print(
        "BLOCK1_EXECUTOR_COMPLETE=PASS",
        flush=True
    )


if __name__ == "__main__":
    main()
