# Copyright (c) 2026 Southeast University
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trip_ai import history_store


class TestConcurrentHistory(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        for name, value in (
            ("RUNS_DIR", self.directory),
            ("INDEX_FILE", self.directory / "index.json"),
        ):
            change = patch.object(history_store, name, value)
            change.start()
            self.addCleanup(change.stop)

    def test_parallel_saves_keep_every_index_entry_and_payload(self) -> None:
        for trial in range(10):
            with self.subTest(trial=trial):
                folder = self.directory / str(trial)
                with (
                    patch.object(history_store, "RUNS_DIR", folder),
                    patch.object(history_store, "INDEX_FILE", folder / "index.json"),
                ):
                    identifiers = self._save_parallel()
                    indexed = history_store.list_runs()
                    self.assertEqual(len(indexed), 8)
                    self.assertEqual({x["run_id"] for x in indexed}, set(identifiers))
                    self._verify_saved_payloads(identifiers)

    def test_parallel_saves_keep_new_runs_with_bounded_history(self) -> None:
        prior = [
            {
                "run_id": f"seed-{i}",
                "title": "seed",
                "created_at": "fixture",
                "path": f"seed-{i}.json",
            }
            for i in range(200)
        ]
        history_store.INDEX_FILE.write_text(json.dumps(prior))
        identifiers = self._save_parallel()
        indexed = history_store.list_runs()
        self.assertEqual(len(indexed), 200)
        self.assertTrue(set(identifiers).issubset({x["run_id"] for x in indexed}))
        self.assertEqual({x["run_id"] for x in indexed[:8]}, set(identifiers))

    def test_list_runs_keeps_existing_entries_during_saves(self) -> None:
        seed = history_store.save_run(result_dict={"seed": True})
        start = threading.Barrier(2)
        done = threading.Event()

        def write() -> None:
            start.wait(timeout=5)
            try:
                for i in range(40):
                    history_store.save_run(result_dict={"worker": i})
            finally:
                done.set()

        def read() -> list[bool]:
            start.wait(timeout=5)
            observations = []
            while True:
                observations.append(
                    seed in {x["run_id"] for x in history_store.list_runs()}
                )
                if done.is_set():
                    return observations

        with ThreadPoolExecutor(max_workers=2) as pool:
            writer, reader = pool.submit(write), pool.submit(read)
            writer.result(timeout=10)
            observations = reader.result(timeout=10)
        self.assertTrue(observations)
        self.assertTrue(
            all(observations), "A concurrent reader observed an empty/truncated index"
        )
        self.assertEqual(len(history_store.list_runs()), 41)

    def test_sequential_round_trip_and_missing_run(self) -> None:
        first = history_store.save_run(result_dict={"value": [1, None]}, title="first")
        second = history_store.save_run(result_dict={"value": 2}, title="second")
        self.assertEqual(
            [x["run_id"] for x in history_store.list_runs()], [second, first]
        )
        self.assertEqual(history_store.load_run(first)["result"], {"value": [1, None]})
        self.assertIsNone(history_store.load_run("missing"))

    def _save_parallel(self) -> list[str]:
        start = threading.Barrier(8)

        def save(worker: int) -> str:
            start.wait(timeout=5)
            return history_store.save_run(
                result_dict={"worker": worker}, title=f"worker {worker}"
            )

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(save, range(8)))

    def _verify_saved_payloads(self, identifiers: list[str]) -> None:
        for worker, run_id in enumerate(identifiers):
            saved = history_store.load_run(run_id)
            self.assertEqual(saved["result"], {"worker": worker})
            self.assertEqual(saved["title"], f"worker {worker}")


if __name__ == "__main__":
    unittest.main()
