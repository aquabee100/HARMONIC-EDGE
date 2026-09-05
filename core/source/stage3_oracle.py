"""Deprecated entry point; use ``stage3_reference.py``.

This filename is retained only for backward compatibility with archived
commands. It executes the preferred numerical-reference runner.
"""
from stage3_reference import main
from harmonic_coop.registered_environment import require_registered_environment
require_registered_environment("stage3_oracle.py")

if __name__ == "__main__":
    main()
