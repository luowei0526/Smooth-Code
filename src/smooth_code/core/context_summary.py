from jsonschema import Draft202012Validator
from pydantic import TypeAdapter
from typing_extensions import TypedDict


class FileDetail(TypedDict):
    文件路径: str
    文件作用: str
    关键代码: str


class ErrorDetail(TypedDict):
    错误描述: str
    原因分析: str
    解决方案: str
    当前状态: str


class UserReference(TypedDict):
    message_id: str
    archive_ref: str


class ToolDetail(TypedDict):
    tool_call_id: str
    tool_name: str
    result_summary: str
    artifact_path: str


class ContextSummary(TypedDict):
    用户目标: str
    关键技术概念: list[str]
    文件与代码: list[FileDetail]
    错误与修复: list[ErrorDetail]
    问题解决过程: list[str]
    用户消息: list[UserReference]
    待办任务: list[str]
    当前工作: str
    下一步: list[str]
    关键决策与约束: list[str]
    工具调用摘要: list[ToolDetail]


SUMMARY_SCHEMA = TypeAdapter(ContextSummary).json_schema()
for definition in (SUMMARY_SCHEMA, *SUMMARY_SCHEMA.get("$defs", {}).values()):
    definition["additionalProperties"] = False
SUMMARY_VALIDATOR = Draft202012Validator(SUMMARY_SCHEMA)
