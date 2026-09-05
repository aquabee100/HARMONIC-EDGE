

import pathlib
import sys


if len(sys.argv) != 4:
    raise SystemExit(
        "usage: generator.py "
        "BASE_EXECUTOR NEW_EXPERIMENT_ID OUTPUT_EXECUTOR"
    )


base_path = pathlib.Path(sys.argv[1])

try:
    experiment_id = int(sys.argv[2])
except ValueError:
    raise SystemExit("experiment id must be an integer")

output_path = pathlib.Path(sys.argv[3])


if experiment_id <= 0:
    raise SystemExit("experiment id must be positive")


if output_path.exists():
    raise SystemExit(
        "refusing to overwrite existing executor: {}".format(
            output_path
        )
    )


text = base_path.read_text(
    encoding="utf-8"
)






replacements = [
    (
        "EXPERIMENT_ID = 448562",
        "EXPERIMENT_ID = {}".format(experiment_id),
        1,
    ),
    (
        "FIRST_SESSION = 1900",
        "FIRST_SESSION = 1950",
        1,
    ),
    (
        "LAST_SESSION = 1949",
        "LAST_SESSION = 1999",
        1,
    ),
    (
        "assert SESSIONS == list(range(1900, 1950))",
        "assert SESSIONS == list(range(1950, 2000))",
        1,
    ),
    (
        '"experiment_id=448562\\n"',
        '"experiment_id={}\\n"'.format(experiment_id),
        1,
    ),
    (
        '"session_range=1900-1949\\n"',
        '"session_range=1950-1999\\n"',
        1,
    ),
]


for old, new, expected_count in replacements:
    actual_count = text.count(old)

    if actual_count != expected_count:
        raise SystemExit(
            "replacement precondition failed: "
            "{!r} expected_count={} actual_count={}".format(
                old,
                expected_count,
                actual_count,
            )
        )

    text = text.replace(
        old,
        new,
        expected_count,
    )





for forbidden in [
    "448562",
    "1900-1949",
    "FIRST_SESSION = 1900",
    "LAST_SESSION = 1949",
    "range(1900, 1950)",
]:
    if forbidden in text:
        raise SystemExit(
            "forbidden stale token remains: {!r}".format(
                forbidden
            )
        )


compile(
    text,
    str(output_path),
    "exec",
)


output_path.write_text(
    text,
    encoding="utf-8",
    newline="\n",
)


print(
    "NEW_EXPERIMENT_ID={}".format(
        experiment_id
    )
)

print("SESSION_RANGE=1950-1999")
print("TRIAL_COUNT=50")
print("INTER_TRIAL_GAP_SECONDS=2.0")
print("APPLICATION_RETRY=false")
print("NEXT_RECEIVER=4")

print(
    "EXECUTOR_DERIVATION=PASS"
)
