"""Run the experiment command line with ``python -m src``."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .cli import main
from .core.runtime import write_json


def _record_registered_completion(exit_code):
    """Implement the `_record_registered_completion` step of the registered research protocol.

    The routine preserves explicit chronology, missingness, and provenance;
    it does not silently impute unavailable evidence or promote diagnostics to claims.
    :param exit_code: Input argument used by this operation.
    :return: Result produced by this operation.
    """
    marker = os.environ.get("LOWDIM_REGISTERED_COMPLETION_PATH")
    if exit_code != 0 or not marker:
        return
    write_json(
        Path(marker),
        {
            "status": "completed",
            "job_id": os.environ.get("LOWDIM_REGISTERED_JOB_ID"),
            "stage": os.environ.get("LOWDIM_REGISTERED_STAGE"),
            "argv": json.loads(os.environ["LOWDIM_REGISTERED_ARGV"]),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        },
    )

if __name__ == "__main__":
    result = main()
    exit_code = 0 if result is None else int(result)
    _record_registered_completion(exit_code)
    raise SystemExit(exit_code)
