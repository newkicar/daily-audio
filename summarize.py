"""Create a Chinese daily report from date-time-named transcript files."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from retry_policy import is_retryable_transport_error

TRANSCRIPT_PATTERN = re.compile(r"^\d{14}$")
DEFAULT_CONTEXT_TOKENS = 32768
SUMMARY_PROMPT = """你负责从中文录音转写文本生成日报数据。只依据用户消息中的转写文本。
待办只保留明确表达的事项；未明确提到的负责人或期限必须返回空字符串，不得推测。
不得添加说话人或录音时间点。关键内容、决定、待办和需要记住的信息都要附一段可在原文中找到的简短逐字依据。
严格返回 JSON 对象，字段为 overview（字符串）、key_points（对象数组，含 content/evidence）、
decisions（对象数组，含 content/evidence）、todos（对象数组，含 task/owner/due/evidence）、
remember（对象数组，含 content/evidence）。不要返回 Markdown 代码块。"""
REPAIR_PROMPT = """你负责核对日报数据。只依据用户消息里的完整转写文本修正列出的条目。
按给出的 section 和 index 返回每个待修正条目。保留原内容，只修正 evidence；无法支持时将 evidence 设为空字符串。
不得新加说话人、录音时间点、负责人或期限。待办负责人或期限未在原文明确提到时必须为空字符串。
严格返回 JSON 对象 {\"items\":[...]}，每项含 section、index，以及该类条目的字段。
key_points、decisions、remember 含 content/evidence；todos 含 task/owner/due/evidence。不要返回 Markdown 代码块。"""
OVERVIEW_PROMPT = """请把用户提供的多段分段概览合并为一段简洁的中文当日概览。
不得补充来源中没有的信息、说话人或录音时间点。严格返回 JSON 对象：{\"overview\":\"...\"}。"""


class DailySummaryError(RuntimeError):
    """Raised when transcripts cannot produce a complete daily report."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class _RejectRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class ModelConfig:
    endpoint: str
    api_key: str
    model: str
    context_tokens: int

    @property
    def max_input_chars(self) -> int:
        return self.context_tokens // 2


def default_data_root() -> Path:
    return Path.home() / "DailyAudio"


def _read_env_file(path: Path) -> dict[str, str]:
    values = {}
    if not path.exists():
        return values
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if not separator or not key.strip():
            raise DailySummaryError(f".env 第 {line_number} 行格式无效，应为 KEY=VALUE。")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _validate_endpoint(endpoint: str) -> None:
    try:
        parsed = urlsplit(endpoint)
        host = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise DailySummaryError("云端日报端点 URL 无效，请检查 OPENAI_BASE_URL。") from error
    is_loopback = False
    if host:
        if host.rstrip(".").casefold() == "localhost":
            is_loopback = True
        else:
            try:
                is_loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                pass
    if not host or parsed.username is not None or parsed.password is not None:
        raise DailySummaryError("云端日报端点 URL 无效，请使用 HTTPS 服务地址。")
    if port == 0:
        raise DailySummaryError("云端日报端点 URL 无效，请检查 OPENAI_BASE_URL。")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and is_loopback):
        raise DailySummaryError("远程云端日报端点必须使用 HTTPS；HTTP 仅允许 localhost 或环回 IP。")


def _model_config(root: Path) -> ModelConfig:
    values = _read_env_file(root / ".env")
    values.update(os.environ)
    missing = [key for key in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL") if not values.get(key)]
    if missing:
        names = "、".join(missing)
        raise DailySummaryError(
            f"云端日报配置不完整：缺少 {names}。请将仓库中的 .env.example 复制到数据目录 .env，"
            "再填写服务地址、密钥和模型；也可通过同名环境变量配置。"
        )
    context_value = values.get("OPENAI_CONTEXT_TOKENS", "").strip()
    try:
        context_tokens = int(context_value) if context_value else DEFAULT_CONTEXT_TOKENS
    except ValueError as error:
        raise DailySummaryError("OPENAI_CONTEXT_TOKENS 必须是至少 4096 的整数。") from error
    if context_tokens < 4096:
        raise DailySummaryError("OPENAI_CONTEXT_TOKENS 必须是至少 4096 的整数。")
    base_url = values["OPENAI_BASE_URL"].rstrip("/")
    if base_url.endswith("/chat/completions"):
        endpoint = base_url
    elif base_url.endswith("/v1"):
        endpoint = f"{base_url}/chat/completions"
    else:
        endpoint = f"{base_url}/v1/chat/completions"
    _validate_endpoint(endpoint)
    return ModelConfig(endpoint, values["OPENAI_API_KEY"], values["OPENAI_MODEL"], context_tokens)


def _summary_date(value: str) -> tuple[str, str]:
    digits = value.replace("-", "")
    if len(digits) != 8 or not digits.isdigit():
        raise DailySummaryError("日期格式应为 YYYYMMDD 或 YYYY-MM-DD。")
    try:
        selected = datetime.strptime(digits, "%Y%m%d").date()
    except ValueError as error:
        raise DailySummaryError(f"日期无效：{value}") from error
    return selected.strftime("%Y%m%d"), selected.strftime("%Y年%m月%d日")


def _read_daily_transcripts(root: Path, day: str) -> str:
    files = []
    for path in root.iterdir():
        if not path.is_file() or path.suffix.lower() != ".txt":
            continue
        if not TRANSCRIPT_PATTERN.fullmatch(path.stem):
            continue
        try:
            recorded_at = datetime.strptime(path.stem, "%Y%m%d%H%M%S")
        except ValueError:
            continue
        if recorded_at.strftime("%Y%m%d") == day:
            files.append(path)
    files.sort(key=lambda path: path.stem)
    if not files:
        raise DailySummaryError(f"没有找到 {day} 当日的转写文件（文件名应为 YYYYMMDDHHMMSS.txt）。")
    texts = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise DailySummaryError(f"转写文件为空，无法生成完整日报：{path.name}")
        texts.append(text)
    return "\n\n".join(texts)


def _split_text(text: str, limit: int) -> list[str]:
    return [text[start : start + limit] for start in range(0, len(text), limit)]


def _chat(config: ModelConfig, system_prompt: str, user_content: str) -> str:
    body = json.dumps(
        {
            "model": config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": min(2048, config.context_tokens // 4),
            "temperature": 0.2,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = Request(
        config.endpoint,
        data=body,
        headers={"Authorization": f"Bearer {config.api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with build_opener(_RejectRedirectHandler()).open(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        error.close()
        retryable = is_retryable_transport_error(error)
        if error.code in (401, 403):
            guidance = "请检查密钥和服务权限。"
        elif error.code == 400:
            guidance = "请检查模型名称和端点设置。"
        else:
            guidance = "请检查服务状态和端点设置。"
        raise DailySummaryError(
            f"云端日报服务返回 HTTP {error.code}。{guidance}敏感响应正文已省略。",
            retryable=retryable,
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        retryable = is_retryable_transport_error(error)
        raise DailySummaryError(
            "无法连接云端日报服务；请检查网络、服务地址和本机代理配置。",
            retryable=retryable,
        ) from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DailySummaryError("云端日报服务返回了无效 JSON。") from error
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise DailySummaryError("云端总结服务响应缺少 choices[0].message.content。") from error
    if not isinstance(content, str):
        raise DailySummaryError("云端总结服务的 message.content 必须是文本。")
    return content.strip()


def _json_object(content: str) -> dict[str, Any]:
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    try:
        value = json.loads(content)
    except json.JSONDecodeError as error:
        raise DailySummaryError(f"云端总结结果不是有效 JSON：{error}") from error
    if not isinstance(value, dict):
        raise DailySummaryError("云端总结结果应为 JSON 对象。")
    return value


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _normalize_summary(value: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {"overview": _text(value.get("overview"))}
    for section in ("key_points", "decisions", "todos", "remember"):
        items = value.get(section, [])
        if not isinstance(items, list):
            raise DailySummaryError(f"云端总结结果字段 {section} 必须是数组。")
        normalized = []
        for item in items:
            if not isinstance(item, dict):
                raise DailySummaryError(f"云端总结结果字段 {section} 包含无效条目。")
            fields = ("task", "owner", "due", "evidence") if section == "todos" else ("content", "evidence")
            normalized.append({field: _text(item.get(field)) for field in fields})
            if section == "todos" and not normalized[-1]["task"]:
                raise DailySummaryError("云端总结结果包含没有事项内容的待办。")
            if section != "todos" and not normalized[-1]["content"]:
                raise DailySummaryError(f"云端总结结果字段 {section} 包含空内容。")
        summary[section] = normalized
    return summary


def _normalized_evidence(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(char for char in normalized if not char.isspace() and not unicodedata.category(char).startswith("P"))


def _has_evidence(transcript: str, evidence: str) -> bool:
    quote = _normalized_evidence(evidence)
    return len(quote) >= 4 and quote in _normalized_evidence(transcript)


def _clear_unstated_todo_metadata(summary: dict[str, Any], transcript: str) -> None:
    source = _normalized_evidence(transcript)
    for item in summary["todos"]:
        evidence = _normalized_evidence(item["evidence"])
        for field in ("owner", "due"):
            value = _normalized_evidence(item[field])
            if value and (value not in evidence or value not in source):
                item[field] = ""


def _unverified(summary: dict[str, Any], transcript: str) -> list[dict[str, Any]]:
    items = []
    for section in ("key_points", "decisions", "todos", "remember"):
        for index, item in enumerate(summary[section]):
            if not _has_evidence(transcript, item["evidence"]):
                items.append({"section": section, "index": index, **item})
    return items


def _apply_corrections(
    summary: dict[str, Any], unverified: list[dict[str, Any]], correction: dict[str, Any]
) -> None:
    corrections = correction.get("items")
    if not isinstance(corrections, list):
        raise DailySummaryError("云端依据修正结果的 items 必须是数组。")
    allowed = {(item["section"], item["index"]) for item in unverified}
    for corrected in corrections:
        if not isinstance(corrected, dict):
            raise DailySummaryError("云端依据修正结果包含无效条目。")
        section = corrected.get("section")
        index = corrected.get("index")
        if (
            not isinstance(section, str)
            or section not in ("key_points", "decisions", "todos", "remember")
            or type(index) is not int
            or (section, index) not in allowed
        ):
            raise DailySummaryError("云端依据修正结果包含未知条目。")
        item = summary[section][index]
        fields = ("task", "owner", "due", "evidence") if section == "todos" else ("content", "evidence")
        for field in fields:
            if field not in corrected:
                continue
            value = corrected[field]
            if not isinstance(value, str):
                raise DailySummaryError(f"云端依据修正字段 {field} 必须是文本。")
            if field not in ("task", "content") or value.strip():
                item[field] = value.strip()


def _extract_chunk(config: ModelConfig, transcript: str) -> dict[str, Any]:
    summary = _normalize_summary(_json_object(_chat(config, SUMMARY_PROMPT, transcript)))
    _clear_unstated_todo_metadata(summary, transcript)
    unverified = _unverified(summary, transcript)
    if unverified:
        correction = json.dumps(
            {"transcript": transcript, "unverified_items": unverified},
            ensure_ascii=False,
        )
        corrected = _json_object(_chat(config, REPAIR_PROMPT, correction))
        _apply_corrections(summary, unverified, corrected)
        _clear_unstated_todo_metadata(summary, transcript)
    for item in _unverified(summary, transcript):
        summary[item["section"]][item["index"]]["confirmed"] = False
    for section in ("key_points", "decisions", "todos", "remember"):
        for item in summary[section]:
            item.setdefault("confirmed", True)
    return summary


def _overview_batches(overviews: list[str], limit: int) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    current_length = 0
    for overview in overviews:
        pieces = _split_text(overview, limit) if len(overview) > limit else [overview]
        for piece in pieces:
            added_length = len(piece) + (2 if current else 0)
            if current and current_length + added_length > limit:
                batches.append(current)
                current = []
                current_length = 0
                added_length = len(piece)
            current.append(piece)
            current_length += added_length
    if current:
        batches.append(current)
    return batches


def _merge_overviews(config: ModelConfig, summaries: list[dict[str, Any]]) -> str:
    overviews = [summary["overview"] for summary in summaries if summary["overview"]]
    if not overviews:
        return "未能从转写中提炼出明确概览。"
    while len(overviews) > 1:
        overviews = [
            _text(_json_object(_chat(config, OVERVIEW_PROMPT, json.dumps(batch, ensure_ascii=False))).get("overview"))
            for batch in _overview_batches(overviews, config.max_input_chars)
        ]
    return overviews[0]


def _combine_items(summaries: list[dict[str, Any]], section: str) -> list[dict[str, Any]]:
    combined: dict[str, dict[str, Any]] = {}
    content_key = "task" if section == "todos" else "content"
    for summary in summaries:
        for item in summary[section]:
            key = _normalized_evidence(item[content_key])
            if not key or key not in combined or (not combined[key]["confirmed"] and item["confirmed"]):
                combined[key] = item
    return list(combined.values())


def _bullet(item: dict[str, Any], section: str) -> str:
    content = " ".join(item["task" if section == "todos" else "content"].split())
    if not item["confirmed"]:
        content += "（待确认）"
    if section == "todos":
        owner = item["owner"] or "未提及"
        due = item["due"] or "未提及"
        content += f"（负责人：{owner}；期限：{due}）"
    return f"- {content}"


def _section_lines(items: list[dict[str, Any]], section: str) -> list[str]:
    return [_bullet(item, section) for item in items] or ["- 无"]


def _render_report(day_label: str, summaries: list[dict[str, Any]], config: ModelConfig) -> str:
    overview = _merge_overviews(config, summaries)
    key_points = _section_lines(_combine_items(summaries, "key_points"), "key_points")
    decisions = _section_lines(_combine_items(summaries, "decisions"), "decisions")
    todos = _section_lines(_combine_items(summaries, "todos"), "todos")
    remember = _section_lines(_combine_items(summaries, "remember"), "remember")
    lines = [
        f"# {day_label} 日报",
        "",
        "## 当日概览",
        "",
        " ".join(overview.split()),
        "",
        "## 关键内容与决定",
        "",
        "### 关键内容",
        *key_points,
        "",
        "### 决定",
        *decisions,
        "",
        "## 待跟进事项",
        "",
        *todos,
        "",
        "## 需要记住",
        "",
        *remember,
        "",
    ]
    return "\n".join(lines)


def run_daily_summary(day: str, root: Path | None = None) -> Path:
    """Summarize all complete transcripts for one day and save a Markdown report."""
    day_key, day_label = _summary_date(day)
    project_root = Path(root) if root is not None else default_data_root()
    if not project_root.is_dir():
        raise DailySummaryError(f"数据目录不存在：{project_root}")
    transcript = _read_daily_transcripts(project_root, day_key)
    config = _model_config(project_root)
    summaries = [_extract_chunk(config, part) for part in _split_text(transcript, config.max_input_chars)]
    report = _render_report(day_label, summaries, config)
    report_path = project_root / f"{day_key}.md"
    temporary_path = report_path.with_name(report_path.name + ".tmp")
    try:
        temporary_path.write_text(report, encoding="utf-8")
        temporary_path.replace(report_path)
    except OSError as error:
        temporary_path.unlink(missing_ok=True)
        raise DailySummaryError(f"无法保存日报 {report_path.name}：{error}") from error
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从当日转写文本生成中文日报")
    parser.add_argument("date", help="日期：YYYYMMDD 或 YYYY-MM-DD")
    parser.add_argument("--root", type=Path, default=default_data_root(), help="数据目录（默认 ~/DailyAudio）")
    args = parser.parse_args(argv)
    try:
        report_path = run_daily_summary(args.date, args.root)
    except DailySummaryError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"日报已保存：{report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
