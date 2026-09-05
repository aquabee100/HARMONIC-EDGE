

import argparse
import collections
import csv
import json
import math
import pathlib
import statistics


PLANNED = list(range(1950, 2000))
PLANNED_SET = set(PLANNED)


def fail(message):
    raise SystemExit("ANALYSIS_FAIL: " + message)


def load_receiver(path):
    lines = pathlib.Path(path).read_text(
        encoding="utf-8",
        errors="strict",
    ).splitlines()

    if not lines:
        fail("empty receiver log: {}".format(path))

    ready = lines[0]
    records = []

    for lineno, line in enumerate(lines[1:], start=2):
        try:
            obj = json.loads(line)
        except Exception as exc:
            fail(
                "{} line {} JSON parse: {}".format(
                    path,
                    lineno,
                    exc,
                )
            )

        if not isinstance(obj, dict):
            fail(
                "{} line {} is not JSON object".format(
                    path,
                    lineno,
                )
            )

        obj = dict(obj)
        obj["_lineno"] = lineno
        records.append(obj)

    return ready, records


def require(record, **expected):
    for key, value in expected.items():
        actual = record.get(key)

        if actual != value:
            fail(
                "session={} line={} field={} expected={!r} actual={!r}".format(
                    record.get("session"),
                    record.get("_lineno"),
                    key,
                    value,
                    actual,
                )
            )


def fmt_number(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    if isinstance(value, float):
        return "{:.6f}".format(value)

    return str(value)


def radio_stats(records):
    rssi = [float(r["rssi"]) for r in records]
    lqi = [float(r["lqi"]) for r in records]

    return {
        "count": len(records),
        "rssi_min": min(rssi),
        "rssi_median": statistics.median(rssi),
        "rssi_mean": statistics.mean(rssi),
        "rssi_max": max(rssi),
        "lqi_min": min(lqi),
        "lqi_median": statistics.median(lqi),
        "lqi_mean": statistics.mean(lqi),
        "lqi_max": max(lqi),
    }


def wilson(successes, total, z=1.959963984540054):
    p = successes / total

    denom = 1.0 + z * z / total

    center = (
        p + z * z / (2.0 * total)
    ) / denom

    half = (
        z
        * math.sqrt(
            p * (1.0 - p) / total
            + z * z / (4.0 * total * total)
        )
        / denom
    )

    return center - half, center + half


parser = argparse.ArgumentParser()

parser.add_argument("--node4", required=True)
parser.add_argument("--node8", required=True)
parser.add_argument("--ledger", required=True)
parser.add_argument("--session-csv", required=True)
parser.add_argument("--summary", required=True)

args = parser.parse_args()






with open(
    args.ledger,
    newline="",
    encoding="utf-8",
) as f:
    ledger = list(csv.DictReader(f))

if len(ledger) != 50:
    fail(
        "source ledger rows expected=50 actual={}".format(
            len(ledger)
        )
    )

source_sessions = [
    int(row["session_id"])
    for row in ledger
]

if source_sessions != PLANNED:
    fail(
        "source session order is not exactly 1950-1999"
    )

for row in ledger:
    session = int(row["session_id"])

    expected = {
        "command_bytes": "28",
        "serial_write_return": "28",
        "source_json_confirmed": "true",
        "frames_emitted": "1",
        "next_receiver": "4",
        "application_retry": "false",
        "source_validation": "PASS",
    }

    for key, value in expected.items():
        if row.get(key) != value:
            fail(
                "source session={} {} expected={!r} actual={!r}".format(
                    session,
                    key,
                    value,
                    row.get(key),
                )
            )






ready4, node4 = load_receiver(args.node4)
ready8, node8 = load_receiver(args.node8)

if "role=relay" not in ready4:
    fail("node4 ready role is not relay")

if "physical_node=4" not in ready4:
    fail("node4 ready physical id mismatch")

if "experiment=448571" not in ready4:
    fail("node4 ready experiment mismatch")

if "session_range=1950-1999" not in ready4:
    fail("node4 ready session range mismatch")

if "role=destination" not in ready8:
    fail("node8 ready role is not destination")

if "physical_node=8" not in ready8:
    fail("node8 ready physical id mismatch")

if "experiment=448571" not in ready8:
    fail("node8 ready experiment mismatch")

if "session_range=1950-1999" not in ready8:
    fail("node8 ready session range mismatch")






if len(node4) != 50:
    fail(
        "node4 post-ready count expected=50 actual={}".format(
            len(node4)
        )
    )

relay_by_session = {}

for record in node4:
    require(
        record,
        harmonic_rx="relay_tx",
        ok=True,
        broadcast=True,
        retry=False,
        task=5,
        type=1,
        component=1,
        sequence=0,
        packet_count=9,
        rx_hop_index=0,
        tx_hop_index=1,
        hop_count=2,
        **{
            "from": 4,
            "to": 8,
            "route_end": 8,
            "useful_len": 88,
        }
    )

    session = int(record["session"])

    if session not in PLANNED_SET:
        fail(
            "unexpected node4 session {}".format(
                session
            )
        )

    if session in relay_by_session:
        fail(
            "duplicate node4 relay event session={}".format(
                session
            )
        )

    relay_by_session[session] = record

if sorted(relay_by_session) != PLANNED:
    fail("node4 relay session set mismatch")









if len(node8) != 99:
    fail(
        "node8 post-ready count expected=99 actual={}".format(
            len(node8)
        )
    )

deliveries = [
    r for r in node8
    if r.get("harmonic_rx") == "deliver"
]

drops = [
    r for r in node8
    if r.get("harmonic_rx") == "drop"
]

other = [
    r for r in node8
    if r.get("harmonic_rx")
    not in {"deliver", "drop"}
]

if other:
    fail(
        "unexpected node8 event types={!r}".format(
            collections.Counter(
                str(r.get("harmonic_rx"))
                for r in other
            )
        )
    )

if len(deliveries) != 50:
    fail(
        "destination deliveries expected=50 actual={}".format(
            len(deliveries)
        )
    )

if len(drops) != 49:
    fail(
        "not-designated overhear drops expected=49 actual={}".format(
            len(drops)
        )
    )

deliver_by_session = {}

for record in deliveries:
    require(
        record,
        harmonic_rx="deliver",
        terminal=True,
        relay=False,
        task=5,
        type=1,
        component=1,
        sequence=0,
        packet_count=9,
        hop_index=1,
        hop_count=2,
        route_start=17,
        route_end=8,
        local=8,
        useful_len=88,
    )

    session = int(record["session"])

    if session not in PLANNED_SET:
        fail(
            "unexpected delivery session {}".format(
                session
            )
        )

    if session in deliver_by_session:
        fail(
            "duplicate delivery session={}".format(
                session
            )
        )

    deliver_by_session[session] = record

if sorted(deliver_by_session) != PLANNED:
    fail("destination delivery session set mismatch")


drop_by_session = {}

for record in drops:
    require(
        record,
        harmonic_rx="drop",
        reason="not_designated",
        task=5,
        type=1,
        component=1,
        sequence=0,
        hop_index=0,
        hop_count=2,
        expected_next=4,
        local=8,
    )

    session = int(record["session"])

    if session not in PLANNED_SET:
        fail(
            "unexpected drop session {}".format(
                session
            )
        )

    if session in drop_by_session:
        fail(
            "duplicate not-designated drop session={}".format(
                session
            )
        )

    drop_by_session[session] = record






if set(relay_by_session) != set(deliver_by_session):
    fail(
        "relay/destination session sets differ"
    )

missing_overhear = [
    s for s in PLANNED
    if s not in drop_by_session
]

if missing_overhear != [1951]:
    fail(
        "unexpected not-designated overhear missing set {!r}".format(
            missing_overhear
        )
    )

first_hop_success = len(relay_by_session)
e2e_success = len(deliver_by_session)
second_hop_success = len(deliver_by_session)

relay_duplicate_count = (
    len(node4) - len(relay_by_session)
)

delivery_duplicate_count = (
    len(deliveries) - len(deliver_by_session)
)

route_violations = 0

source_retries = sum(
    1
    for row in ledger
    if row["application_retry"] != "false"
)

relay_retries = sum(
    1
    for r in node4
    if r["retry"] is not False
)

if source_retries != 0:
    fail("source application retry observed")

if relay_retries != 0:
    fail("relay retry flag observed")

if relay_duplicate_count != 0:
    fail("duplicate relay events observed")

if delivery_duplicate_count != 0:
    fail("duplicate destination deliveries observed")







relay_radio = radio_stats(node4)
dest_radio = radio_stats(deliveries)
overhear_radio = radio_stats(drops)

block3_ci = wilson(
    e2e_success,
    50,
)

second_hop_ci = wilson(
    second_hop_success,
    first_hop_success,
)






csv_path = pathlib.Path(args.session_csv)

with csv_path.open(
    "x",
    newline="",
    encoding="utf-8",
) as f:

    fields = [
        "session_id",
        "source_write",
        "source_frames_emitted",
        "source_retry",
        "relay_tx",
        "relay_retry",
        "relay_rssi_dbm",
        "relay_lqi",
        "destination_deliver",
        "destination_rssi_dbm",
        "destination_lqi",
        "not_designated_overhear_drop",
        "route_ok",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fields,
    )

    writer.writeheader()

    ledger_by_session = {
        int(r["session_id"]): r
        for r in ledger
    }

    for session in PLANNED:

        source = ledger_by_session[session]
        relay = relay_by_session[session]
        dest = deliver_by_session[session]

        writer.writerow({
            "session_id": session,
            "source_write": 1,
            "source_frames_emitted":
                source["frames_emitted"],
            "source_retry":
                source["application_retry"],
            "relay_tx": 1,
            "relay_retry":
                str(relay["retry"]).lower(),
            "relay_rssi_dbm":
                relay["rssi"],
            "relay_lqi":
                relay["lqi"],
            "destination_deliver": 1,
            "destination_rssi_dbm":
                dest["rssi"],
            "destination_lqi":
                dest["lqi"],
            "not_designated_overhear_drop":
                1 if session in drop_by_session else 0,
            "route_ok": 1,
        })






summary = pathlib.Path(args.summary)

with summary.open(
    "x",
    encoding="utf-8",
) as f:

    def emit(key, value):
        f.write(
            "{}={}\n".format(
                key,
                fmt_number(value),
            )
        )

    f.write(
        "HARMONIC-EDGE\n"
        "BLOCK3 REPLACEMENT-1 EXECUTION-2 FINAL ANALYSIS\n"
        "================================================\n\n"
    )

    emit("STATUS", "PASS")
    emit("EXPERIMENT_ID", 448571)

    emit("SESSION_RANGE", "1950-1999")
    emit("SOURCE_TRANSMISSIONS", 50)

    emit("FIRST_HOP_RELAY_SUCCESS_COUNT", first_hop_success)
    emit("FIRST_HOP_RELAY_DENOMINATOR", 50)
    emit("FIRST_HOP_RELAY_PERCENT", first_hop_success / 50 * 100)

    emit("END_TO_END_DELIVERY_COUNT", e2e_success)
    emit("END_TO_END_DELIVERY_DENOMINATOR", 50)
    emit("END_TO_END_DELIVERY_PERCENT", e2e_success / 50 * 100)

    emit(
        "END_TO_END_WILSON95_LOWER_PERCENT",
        block3_ci[0] * 100,
    )

    emit(
        "END_TO_END_WILSON95_UPPER_PERCENT",
        block3_ci[1] * 100,
    )

    emit(
        "CONDITIONAL_SECOND_HOP_SUCCESS_COUNT",
        second_hop_success,
    )

    emit(
        "CONDITIONAL_SECOND_HOP_DENOMINATOR",
        first_hop_success,
    )

    emit(
        "CONDITIONAL_SECOND_HOP_PERCENT",
        second_hop_success / first_hop_success * 100,
    )

    emit(
        "CONDITIONAL_SECOND_HOP_WILSON95_LOWER_PERCENT",
        second_hop_ci[0] * 100,
    )

    emit(
        "CONDITIONAL_SECOND_HOP_WILSON95_UPPER_PERCENT",
        second_hop_ci[1] * 100,
    )

    emit("END_TO_END_MISSED_SESSIONS", "NONE")
    emit("FIRST_HOP_MISSED_SESSIONS", "NONE")
    emit("POST_RELAY_MISSED_SESSIONS", "NONE")

    emit("ROUTE_VIOLATIONS", route_violations)

    emit(
        "NOT_DESIGNATED_ROUTE_ENFORCEMENT_DROPS",
        len(drops),
    )

    emit(
        "NOT_DESIGNATED_OVERHEAR_MISSING_SESSION",
        1951,
    )

    emit("DUPLICATE_RELAY_EVENTS", relay_duplicate_count)
    emit("DUPLICATE_DELIVERY_EVENTS", delivery_duplicate_count)

    emit("SOURCE_APPLICATION_RETRIES", source_retries)
    emit("RELAY_RETRY_FLAGS", relay_retries)
    emit("APPLICATION_LAYER_RETRY_USED", "false")

    emit("RELAY_RSSI_COUNT", relay_radio["count"])
    emit("RELAY_RSSI_MIN_DBM", relay_radio["rssi_min"])
    emit("RELAY_RSSI_MEDIAN_DBM", relay_radio["rssi_median"])
    emit("RELAY_RSSI_MEAN_DBM", relay_radio["rssi_mean"])
    emit("RELAY_RSSI_MAX_DBM", relay_radio["rssi_max"])

    emit("RELAY_LQI_MIN", relay_radio["lqi_min"])
    emit("RELAY_LQI_MEDIAN", relay_radio["lqi_median"])
    emit("RELAY_LQI_MEAN", relay_radio["lqi_mean"])
    emit("RELAY_LQI_MAX", relay_radio["lqi_max"])

    emit("DESTINATION_RSSI_COUNT", dest_radio["count"])
    emit("DESTINATION_RSSI_MIN_DBM", dest_radio["rssi_min"])
    emit("DESTINATION_RSSI_MEDIAN_DBM", dest_radio["rssi_median"])
    emit("DESTINATION_RSSI_MEAN_DBM", dest_radio["rssi_mean"])
    emit("DESTINATION_RSSI_MAX_DBM", dest_radio["rssi_max"])

    emit("DESTINATION_LQI_MIN", dest_radio["lqi_min"])
    emit("DESTINATION_LQI_MEDIAN", dest_radio["lqi_median"])
    emit("DESTINATION_LQI_MEAN", dest_radio["lqi_mean"])
    emit("DESTINATION_LQI_MAX", dest_radio["lqi_max"])

    emit(
        "OVERHEARD_SOURCE_HOP_RSSI_COUNT",
        overhear_radio["count"],
    )

    emit(
        "OVERHEARD_SOURCE_HOP_RSSI_MEDIAN_DBM",
        overhear_radio["rssi_median"],
    )

    emit(
        "OVERHEARD_SOURCE_HOP_LQI_MEDIAN",
        overhear_radio["lqi_median"],
    )

    emit("SOURCE_TO_RELAY_ROUTE", "17->4")
    emit("RELAY_TO_DESTINATION_ROUTE", "4->8")
    emit("FULL_ROUTE", "17->4->8")

    emit("OUTCOME_ANALYSIS_COMPLETE", "true")
    emit("BLOCK3_REPLACEMENT1_EXECUTION2_ANALYSIS", "PASS")


print("BLOCK3_FINAL_ANALYSIS=PASS")
print("SOURCE_TRANSMISSIONS=50")
print("FIRST_HOP_RELAY_SUCCESS=50/50")
print("END_TO_END_DELIVERY=50/50")
print("CONDITIONAL_SECOND_HOP_DELIVERY=50/50")
print("ROUTE_VIOLATIONS=0")
print("APPLICATION_LAYER_RETRY_USED=false")
print("DUPLICATE_RELAY_EVENTS=0")
print("DUPLICATE_DELIVERY_EVENTS=0")
print("NOT_DESIGNATED_ROUTE_ENFORCEMENT_DROPS=49")
print("NOT_DESIGNATED_OVERHEAR_MISSING_SESSION=1951")

print(
    "RELAY_RSSI_MIN_MEDIAN_MAX={}/{}/{}".format(
        fmt_number(relay_radio["rssi_min"]),
        fmt_number(relay_radio["rssi_median"]),
        fmt_number(relay_radio["rssi_max"]),
    )
)

print(
    "RELAY_LQI_MIN_MEDIAN_MAX={}/{}/{}".format(
        fmt_number(relay_radio["lqi_min"]),
        fmt_number(relay_radio["lqi_median"]),
        fmt_number(relay_radio["lqi_max"]),
    )
)

print(
    "DESTINATION_RSSI_MIN_MEDIAN_MAX={}/{}/{}".format(
        fmt_number(dest_radio["rssi_min"]),
        fmt_number(dest_radio["rssi_median"]),
        fmt_number(dest_radio["rssi_max"]),
    )
)

print(
    "DESTINATION_LQI_MIN_MEDIAN_MAX={}/{}/{}".format(
        fmt_number(dest_radio["lqi_min"]),
        fmt_number(dest_radio["lqi_median"]),
        fmt_number(dest_radio["lqi_max"]),
    )
)

print(
    "BLOCK3_E2E_WILSON95_PERCENT={:.3f}-{:.3f}".format(
        block3_ci[0] * 100,
        block3_ci[1] * 100,
    )
)
