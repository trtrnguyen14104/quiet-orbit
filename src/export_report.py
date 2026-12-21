"""Print the latest completed report for one store, or select a specific run."""

import argparse
import json
import sys
from uuid import UUID

from src.config import load_config
from src.storage.postgres import PostgresStateRepository


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=UUID)
    args = parser.parse_args()
    try:
        config = load_config(dry_run=True)
        if not config.database_url or not config.file_search_store_name:
            raise ValueError
        with PostgresStateRepository(
            config.database_url, config.file_search_store_name, read_only=True,
        ) as state:
            report = state.read_report(args.run_id)
    except Exception:
        print("Cannot read report. Check store, database and run ID.", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
