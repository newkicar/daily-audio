import io
import json
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from summarize import DailySummaryError, run_daily_summary


def summary_response():
    return {
        "overview": "当天讨论并确认了供应商报价。",
        "key_points": [
            {"content": "报价周五前有效", "evidence": "报价周五前有效"}
        ],
        "decisions": [
            {"content": "周五前确认报价", "evidence": "决定周五前确认报价"}
        ],
        "todos": [
            {
                "task": "联系供应商确认报价",
                "owner": "王芳",
                "due": "下周一",
                "evidence": "联系供应商确认报价",
            }
        ],
        "remember": [
            {"content": "报价有效期至周五", "evidence": "报价有效期至周五"}
        ],
    }


def correction_response(summary):
    return {
        "items": [
            {"section": section, "index": index, **item}
            for section in ("key_points", "decisions", "todos", "remember")
            for index, item in enumerate(summary[section])
        ]
    }


@contextmanager
def fake_summary_service(responder):
    state = {"requests": [], "redirects": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            request = json.loads(self.rfile.read(length))
            state["requests"].append(
                {"request": request, "authorization": self.headers.get("Authorization"), "path": self.path}
            )
            status, payload, *response_headers = responder(request, len(state["requests"]))
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if response_headers:
                for name, value in response_headers[0].items():
                    self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            state["redirects"].append(
                {"authorization": self.headers.get("Authorization"), "path": self.path}
            )
            content = json.dumps(summary_response(), ensure_ascii=False)
            body = json.dumps(
                {"choices": [{"message": {"content": content}}]}, ensure_ascii=False
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@contextmanager
def use_local_env_file():
    with patch.dict(os.environ):
        for key in tuple(os.environ):
            if key.startswith("OPENAI_"):
                del os.environ[key]
        yield


class DailySummaryTests(unittest.TestCase):
    def test_missing_configuration_points_to_the_template_and_environment_variables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101090000.txt").write_text("合成转写正文。", encoding="utf-8")

            with use_local_env_file(), self.assertRaises(DailySummaryError) as raised:
                run_daily_summary("20350101", root)

            message = str(raised.exception)
            self.assertIn("OPENAI_BASE_URL", message)
            self.assertIn(".env.example", message)
            self.assertIn("环境变量", message)

    def test_rejects_non_loopback_http_endpoint_before_sending_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101090000.txt").write_text("合成转写正文。", encoding="utf-8")
            (root / ".env").write_text(
                "OPENAI_BASE_URL=http://summary.example.test/v1\n"
                "OPENAI_API_KEY=local-test-key\nOPENAI_MODEL=test-model\n",
                encoding="utf-8",
            )

            with patch(
                "summarize.build_opener", side_effect=AssertionError("request must not be sent")
            ) as build_opener:
                with use_local_env_file(), self.assertRaisesRegex(DailySummaryError, "HTTPS"):
                    run_daily_summary("20350101", root)
                build_opener.assert_not_called()

    def test_remote_error_output_does_not_include_response_body_or_private_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript_marker = "PRIVATE_TRANSCRIPT_MARKER"
            key_marker = "PRIVATE_API_KEY_MARKER"
            service_marker = "PRIVATE_SERVICE_RESPONSE_MARKER"
            (root / "20350101090000.txt").write_text(transcript_marker, encoding="utf-8")

            def fail(_request, _number):
                return 503, {
                    "error": {
                        "message": f"{service_marker} {key_marker} {transcript_marker}"
                    }
                }

            with fake_summary_service(fail) as (base_url, _service):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\n"
                    f"OPENAI_API_KEY={key_marker}\nOPENAI_MODEL=test-model\n",
                    encoding="utf-8",
                )
                output = io.StringIO()
                errors = io.StringIO()
                with (
                    use_local_env_file(),
                    redirect_stdout(output),
                    redirect_stderr(errors),
                    self.assertRaisesRegex(DailySummaryError, "HTTP 503") as raised,
                ):
                    run_daily_summary("20350101", root)

            emitted = str(raised.exception) + output.getvalue() + errors.getvalue()
            for marker in (transcript_marker, key_marker, service_marker):
                self.assertNotIn(marker, emitted)

    def test_does_not_follow_service_redirects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101090000.txt").write_text("合成转写正文。", encoding="utf-8")

            def redirect(_request, _number):
                return 303, {"message": "redirect"}, {"Location": "/redirect-target"}

            with fake_summary_service(redirect) as (base_url, service):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\n"
                    "OPENAI_API_KEY=local-test-key\nOPENAI_MODEL=test-model\n",
                    encoding="utf-8",
                )
                with use_local_env_file(), self.assertRaisesRegex(DailySummaryError, "HTTP 303"):
                    run_daily_summary("20350101", root)

            self.assertEqual(len(service["requests"]), 1)
            self.assertEqual(service["requests"][0]["path"], "/v1/chat/completions")
            self.assertEqual(service["redirects"], [])

    def test_reads_sorted_transcripts_and_writes_chinese_report_using_env_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101140000.txt").write_text("下午转写：联系供应商确认报价。", encoding="utf-8")
            (root / "20350101090000.txt").write_text(
                "上午转写：决定周五前确认报价，报价周五前有效，报价有效期至周五。", encoding="utf-8"
            )
            (root / "20350102100000.txt").write_text("其他日期内容。", encoding="utf-8")

            def respond(_request, _number):
                return 200, {"choices": [{"message": {"content": json.dumps(summary_response(), ensure_ascii=False)}}]}

            with fake_summary_service(respond) as (base_url, service):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\n"
                    "OPENAI_API_KEY=local-test-secret\n"
                    "OPENAI_MODEL=test-model\n"
                    "OPENAI_CONTEXT_TOKENS=\n",
                    encoding="utf-8",
                )

                with use_local_env_file(), patch.dict(os.environ, {"OPENAI_MODEL": "environment-model"}):
                    report_path = run_daily_summary("20350101", root)

            self.assertEqual(report_path, root / "20350101.md")
            user_content = service["requests"][0]["request"]["messages"][1]["content"]
            self.assertEqual(
                user_content,
                "上午转写：决定周五前确认报价，报价周五前有效，报价有效期至周五。\n\n"
                "下午转写：联系供应商确认报价。",
            )
            self.assertEqual(service["requests"][0]["request"]["model"], "environment-model")
            self.assertEqual(service["requests"][0]["authorization"], "Bearer local-test-secret")
            self.assertEqual(service["requests"][0]["path"], "/v1/chat/completions")
            report = report_path.read_text(encoding="utf-8")
            for heading in ("当日概览", "关键内容与决定", "待跟进事项", "需要记住"):
                self.assertIn(f"## {heading}", report)
            self.assertIn("负责人：未提及", report)
            self.assertIn("期限：未提及", report)
            self.assertNotIn("20350101090000", report)

    def test_corrects_unverified_items_once_then_marks_them_for_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101090000.txt").write_text("原文只提到项目周五评审。", encoding="utf-8")
            unsupported = summary_response()
            unsupported["key_points"][0]["evidence"] = "报价周五前有效"
            unsupported["decisions"][0]["evidence"] = "决定周五前确认报价"
            unsupported["todos"][0]["evidence"] = "联系供应商确认报价"
            unsupported["remember"][0]["evidence"] = "报价有效期至周五"

            def respond(_request, number):
                result = unsupported if number == 1 else correction_response(unsupported)
                return 200, {"choices": [{"message": {"content": json.dumps(result, ensure_ascii=False)}}]}

            with fake_summary_service(respond) as (base_url, service):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\nOPENAI_API_KEY=test\nOPENAI_MODEL=test\n",
                    encoding="utf-8",
                )
                with use_local_env_file():
                    report_path = run_daily_summary("20350101", root)

            self.assertEqual(len(service["requests"]), 2)
            self.assertIn("原文只提到项目周五评审。", service["requests"][1]["request"]["messages"][1]["content"])
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("报价周五前有效（待确认）", report)

    def test_accepts_corrected_evidence_and_explicit_todo_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101090000.txt").write_text(
                "王芳负责在周五前联系供应商确认报价。报价有效至周五。", encoding="utf-8"
            )
            initial = {
                "overview": "确认报价跟进安排。",
                "key_points": [{"content": "报价有效至周五", "evidence": "报价周日到期"}],
                "decisions": [],
                "todos": [
                    {
                        "task": "联系供应商确认报价",
                        "owner": "王芳",
                        "due": "周五前",
                        "evidence": "王芳负责在周五前联系供应商确认报价",
                    }
                ],
                "remember": [],
            }
            corrected = {
                "items": [
                    {
                        "section": "key_points",
                        "index": 0,
                        "content": "报价有效至周五",
                        "evidence": "报价有效至周五",
                    }
                ]
            }

            def respond(_request, number):
                result = initial if number == 1 else corrected
                return 200, {"choices": [{"message": {"content": json.dumps(result, ensure_ascii=False)}}]}

            with fake_summary_service(respond) as (base_url, service):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\nOPENAI_API_KEY=test\nOPENAI_MODEL=test\n",
                    encoding="utf-8",
                )
                with use_local_env_file():
                    report_path = run_daily_summary("20350101", root)

            self.assertEqual(len(service["requests"]), 2)
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("报价有效至周五\n", report)
            self.assertNotIn("报价有效至周五（待确认）", report)
            self.assertIn("负责人：王芳；期限：周五前", report)

    def test_keeps_an_unsupported_item_if_the_correction_response_drops_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101090000.txt").write_text("今天只简单讨论了项目安排。", encoding="utf-8")
            initial = {
                "overview": "讨论项目安排。",
                "key_points": [{"content": "下周启动新项目", "evidence": "下周启动新项目"}],
                "decisions": [],
                "todos": [],
                "remember": [],
            }
            correction = {"items": []}

            def respond(_request, number):
                result = initial if number == 1 else correction
                return 200, {"choices": [{"message": {"content": json.dumps(result, ensure_ascii=False)}}]}

            with fake_summary_service(respond) as (base_url, _service):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\nOPENAI_API_KEY=test\nOPENAI_MODEL=test\n",
                    encoding="utf-8",
                )
                with use_local_env_file():
                    report_path = run_daily_summary("20350101", root)

            report = report_path.read_text(encoding="utf-8")
            self.assertIn("下周启动新项目（待确认）", report)

    def test_splits_long_transcript_and_sends_the_tail_in_a_later_summary_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcript = "开头记录。" + "中间内容。" * 1500 + "尾部关键标记。"
            (root / "20350101090000.txt").write_text(transcript, encoding="utf-8")

            empty_summary = {
                "overview": "已提炼一段内容。",
                "key_points": [],
                "decisions": [],
                "todos": [],
                "remember": [],
            }

            def respond(_request, _number):
                return 200, {"choices": [{"message": {"content": json.dumps(empty_summary, ensure_ascii=False)}}]}

            with fake_summary_service(respond) as (base_url, service):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\n"
                    "OPENAI_API_KEY=test\nOPENAI_MODEL=test\nOPENAI_CONTEXT_TOKENS=4096\n",
                    encoding="utf-8",
                )
                with use_local_env_file():
                    run_daily_summary("20350101", root)

            extraction_requests = [
                item["request"]
                for item in service["requests"]
                if item["request"]["messages"][0]["content"].startswith("你负责从中文录音转写文本")
            ]
            self.assertGreater(len(extraction_requests), 1)
            sent_transcript = "".join(request["messages"][1]["content"] for request in extraction_requests)
            self.assertEqual(sent_transcript, transcript)
            self.assertIn("尾部关键标记。", sent_transcript)

    def test_reports_cloud_failure_without_writing_a_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "20350101090000.txt").write_text("当天转写。", encoding="utf-8")

            def fail(_request, _number):
                return 503, {"error": {"message": "service maintenance"}}

            with fake_summary_service(fail) as (base_url, _service):
                (root / ".env").write_text(
                    f"OPENAI_BASE_URL={base_url}/v1\nOPENAI_API_KEY=test\nOPENAI_MODEL=test\n",
                    encoding="utf-8",
                )
                with use_local_env_file(), self.assertRaisesRegex(DailySummaryError, "HTTP 503"):
                    run_daily_summary("20350101", root)

            self.assertFalse((root / "20350101.md").exists())


if __name__ == "__main__":
    unittest.main()
