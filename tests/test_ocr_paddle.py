# Copyright (c) 2025 Southeast University
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import unittest
from unittest.mock import patch

from trip_ai.agents.core import GlobalContext
from trip_ai.agents.event_understanding import EventUnderstandingAgent
from trip_ai.config import Settings
from trip_ai.ocr_paddle import parse_with_paddle_layout_parsing


class FakeResponse:
    def __init__(self, pages: list[str]):
        self._payload = {
            "result": {
                "layoutParsingResults": [{"markdown": {"text": page}} for page in pages],
            }
        }

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return self._payload


class ExtractionClient:
    @staticmethod
    def chat_completions(**kwargs) -> str:
        return '{"confidence": 0.9, "evidence": []}'


class ParseWithPaddleLayoutParsingTest(unittest.TestCase):
    def parse(self, filename: str, pages: list[str]):
        with patch("trip_ai.ocr_paddle.requests.post", return_value=FakeResponse(pages)) as post:
            result = parse_with_paddle_layout_parsing(
                settings=Settings(paddle_ocr_token="stub"),
                file_bytes=b"mock document bytes",
                filename=filename,
            )
        return result, post

    def test_pdf_keeps_all_page_markdown_and_plain_text(self):
        first_page = "# Incident summary\nLocation: G15 K10"
        second_page = "Response details\nLane: 2 blocked"

        result, post = self.parse("incident.pdf", [first_page, second_page])

        self.assertEqual(result.markdown, f"{first_page}\n\n---\n\n{second_page}")
        self.assertEqual(
            result.plain_text,
            "Incident summary\nLocation: G15 K10\n\nResponse details\nLane: 2 blocked",
        )
        self.assertEqual(post.call_args.kwargs["json"]["fileType"], 0)

    def test_event_agent_receives_all_pdf_page_text(self):
        pages = [
            "# Incident summary\nLocation: G15 K10",
            "Response details\nLane: 2 blocked",
        ]
        ctx = GlobalContext(
            working_memory={
                "settings": Settings(paddle_ocr_token="stub"),
                "llm_client": ExtractionClient(),
                "uploaded_files": [
                    {
                        "filename": "incident.pdf",
                        "mime": "application/pdf",
                        "bytes": b"mock document bytes",
                    }
                ],
                "input_text": "",
            }
        )

        with patch("trip_ai.ocr_paddle.requests.post", return_value=FakeResponse(pages)):
            EventUnderstandingAgent().run(ctx=ctx)

        event_text = ctx.working_memory["event_text"]
        self.assertIn("Location: G15 K10", event_text)
        self.assertIn("Lane: 2 blocked", event_text)

    def test_single_page_pdf_and_image_are_unchanged(self):
        markdown = "# Incident summary\nLocation: G15 K10"
        expected = (markdown, "Incident summary\nLocation: G15 K10")

        for filename, file_type in (("single-page.pdf", 0), ("incident.png", 1)):
            with self.subTest(filename=filename):
                result, post = self.parse(filename, [markdown])
                self.assertEqual((result.markdown, result.plain_text), expected)
                self.assertEqual(post.call_args.kwargs["json"]["fileType"], file_type)


if __name__ == "__main__":
    unittest.main()
