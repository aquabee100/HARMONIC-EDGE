

import argparse
import json
import sys
import time

import serial


PORT = "/dev/ttyA8_M3"
BAUD = 500000


def fail(message):
    print(
        "CONFIG_SELFTEST_DRIVER_ERROR={}".format(
            message
        ),
        flush=True,
    )
    raise SystemExit(1)


def parse_objects(lines):
    objects = []

    for line in lines:
        pos = line.find("{")

        if pos < 0:
            continue

        try:
            obj = json.loads(line[pos:])
        except Exception:
            continue

        if isinstance(obj, dict):
            objects.append(obj)

    return objects


def require_object(lines, predicate, label):
    for obj in parse_objects(lines):
        try:
            if predicate(obj):
                return obj
        except Exception:
            pass

    fail(label)


def read_response(ser, timeout=2.5, quiet=0.25):
    deadline = time.monotonic() + timeout
    last_data = None
    lines = []

    while time.monotonic() < deadline:
        raw = ser.readline()

        if raw:
            text = raw.decode(
                "utf-8",
                errors="replace",
            ).rstrip("\r\n")

            if text:
                print(
                    "SERIAL {}".format(text),
                    flush=True,
                )
                lines.append(text)

            last_data = time.monotonic()
            continue

        if (
            lines
            and last_data is not None
            and time.monotonic() - last_data >= quiet
        ):
            break

    if not lines:
        fail("no_serial_response")

    return lines


def send(ser, command):
    print(
        "COMMAND_SENT={}".format(command),
        flush=True,
    )

    data = (command + "\n").encode("ascii")

    written = ser.write(data)
    ser.flush()

    if written != len(data):
        fail(
            "short_serial_write_{}_{}".format(
                written,
                len(data),
            )
        )

    return read_response(ser)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--node-id",
        type=int,
        required=True,
        choices=(4, 8, 17),
    )

    args = parser.parse_args()

    node_id = args.node_id

    print(
        "HARMONIC_CONFIG_SELFTEST_LOG_BEGIN",
        flush=True,
    )

    print(
        "EXPERIMENT_ID=448571",
        flush=True,
    )

    print(
        "PHYSICAL_NODE={}".format(node_id),
        flush=True,
    )

    print(
        "SESSION_RANGE=1950-1999",
        flush=True,
    )

    print(
        "SERIAL_PORT={}".format(PORT),
        flush=True,
    )

    print(
        "SERIAL_BAUD={}".format(BAUD),
        flush=True,
    )

    ser = serial.Serial(
        port=PORT,
        baudrate=BAUD,
        timeout=0.10,
        write_timeout=1.0,
    )

    try:
        time.sleep(0.20)

        ser.reset_input_buffer()
        ser.reset_output_buffer()






        lines = send(
            ser,
            "node {}".format(node_id),
        )

        require_object(
            lines,
            lambda o: (
                o.get("ack") == "node"
                and o.get("ok") is True
                and int(o.get("node_id")) == node_id
            ),
            "node_assignment_validation_failed",
        )

        lines = send(
            ser,
            "node",
        )

        require_object(
            lines,
            lambda o: (
                o.get("node_configured") is True
                and int(o.get("node_id")) == node_id
            ),
            "node_query_validation_failed",
        )

        print(
            "NODE_ID_CONFIGURATION=PASS",
            flush=True,
        )

        lines = send(
            ser,
            "channel 26",
        )

        require_object(
            lines,
            lambda o: o.get("ack") == "channel",
            "channel_ack_validation_failed",
        )

        print(
            "CHANNEL_26_CONFIGURATION=PASS",
            flush=True,
        )

        lines = send(
            ser,
            "power -17",
        )

        require_object(
            lines,
            lambda o: o.get("ack") == "power",
            "power_ack_validation_failed",
        )

        print(
            "POWER_MINUS17_DBM_CONFIGURATION=PASS",
            flush=True,
        )

        lines = send(
            ser,
            "proto_test",
        )

        require_object(
            lines,
            lambda o: (
                o.get("protocol_selftest") == "PASS"
                and int(o.get("frame_bytes")) == 116
                and int(o.get("header_bytes")) == 28
                and int(o.get("app_bytes")) == 88
                and o.get("crc_negative") == "PASS"
            ),
            "protocol_selftest_validation_failed",
        )

        print(
            "PROTOCOL_SELFTEST=PASS",
            flush=True,
        )

        lines = send(
            ser,
            "rx_gate_test",
        )

        require_object(
            lines,
            lambda o: (
                o.get("rx_gate_selftest") == "PASS"
                and o.get("designated_accept") == "PASS"
                and o.get("not_designated_drop") == "PASS"
                and o.get("unconfigured_drop") == "PASS"
                and o.get("crc_drop") == "PASS"
                and o.get("nonharmonic_passthrough") == "PASS"
                and o.get("relay") is False
            ),
            "rx_gate_selftest_validation_failed",
        )

        print(
            "RX_GATE_SELFTEST=PASS",
            flush=True,
        )

        lines = send(
            ser,
            "relay_core_test",
        )

        require_object(
            lines,
            lambda o: (
                o.get("relay_core_selftest") == "PASS"
                and o.get("dedup") == "PASS"
                and o.get("input_immutable") == "PASS"
                and o.get("hop_advance") == "PASS"
                and int(o.get("next_receiver")) == 4
                and o.get("terminal_detection") == "PASS"
                and o.get("fresh_serialize_crc") == "PASS"
                and o.get("radio_tx") is False
            ),
            "relay_core_selftest_validation_failed",
        )

        print(
            "RELAY_CORE_SELFTEST=PASS",
            flush=True,
        )

        lines = send(
            ser,
            "inject_multihop_17_4_8_test",
        )

        require_object(
            lines,
            lambda o: (
                o.get("multihop_source_selftest") == "PASS"
                and int(o.get("global_packet_row")) == 509
                and int(o.get("global_component_row")) == 30
                and int(o.get("task")) == 5
                and int(o.get("component")) == 1
                and int(o.get("sequence")) == 0
                and int(o.get("packet_count")) == 9
                and int(o.get("useful_len")) == 88
                and o.get("route") == "17->4->8"
                and int(o.get("hop_index")) == 0
                and int(o.get("hop_count")) == 2
                and int(o.get("next_hop_0")) == 4
                and int(o.get("next_hop_1")) == 8
                and o.get("payload_pattern")
                    == "byte_index_0_to_87"
                and int(o.get("frame_bytes")) == 116
                and o.get("radio_tx") is False
            ),
            "multihop_source_selftest_validation_failed",
        )

        print(
            "MULTIHOP_ROW509_SOURCE_SELFTEST=PASS",
            flush=True,
        )

    finally:
        ser.close()

    print(
        "LIVE_INJECT_COMMAND_SENT=false",
        flush=True,
    )

    print(
        "RELIABILITY_TX_EXECUTED=false",
        flush=True,
    )

    print(
        "RELIABILITY_TRIAL_EXECUTED=false",
        flush=True,
    )

    print(
        "SESSION_1950_1999_CONSUMED_COUNT=0",
        flush=True,
    )

    print(
        "NODE_CONFIG_SELFTEST_COMPLETE=PASS",
        flush=True,
    )

    print(
        "HARMONIC_CONFIG_SELFTEST_LOG_END",
        flush=True,
    )


if __name__ == "__main__":
    main()
