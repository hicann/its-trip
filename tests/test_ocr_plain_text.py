# Copyright (c) 2026 Southeast University
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import unittest
from unittest.mock import patch

from trip_ai.config import Settings
from trip_ai.ocr_paddle import _markdown_to_text, parse_with_paddle_layout_parsing


class OcrPlainTextTests(unittest.TestCase):
    def test_preserves_negative_measurements(self):
        for line in ("-4°C", "-12 km", "-0.5 m", "气温 -4°C"):
            with self.subTest(line=line):
                self.assertEqual(_markdown_to_text(line), line)

    def test_removes_list_marker_but_keeps_item_text(self):
        cases = (("- road closed", "road closed"), ("-\t封路", "封路"), ("  - -4°C", "-4°C"))
        for line, expected in cases:
            with self.subTest(line=line):
                self.assertEqual(_markdown_to_text(line), expected)

    def test_standalone_markers_stay_out_of_plain_text(self):
        for marker in ("-", "---"):
            with self.subTest(marker=marker):
                self.assertEqual(_markdown_to_text(f"上文\n{marker}\n下文"), "上文\n\n下文")

    def test_layout_response_preserves_sign_in_plain_text_and_original_markdown(self):
        markdown = "## 路况\n-4°C\n- 道路结冰"
        raw = {"result": {"layoutParsingResults": [{"markdown": {"text": markdown}}]}}
        with patch("trip_ai.ocr_paddle.requests.post") as post:
            post.return_value.json.return_value = raw
            parsed = parse_with_paddle_layout_parsing(
                settings=Settings(paddle_ocr_token="test"),
                file_bytes=b"image",
                filename="road.png",
            )
        self.assertEqual(parsed.markdown, markdown)
        self.assertEqual(parsed.plain_text, "路况\n-4°C\n道路结冰")
