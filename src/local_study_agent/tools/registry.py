"""Restricted tool definitions (allowlist for PR1–PR4 Agent, including PR4 check_support)."""

from __future__ import annotations

from typing import Any

TOOL_ALLOWLIST: tuple[str, ...] = (
    "search_documents",
    "read_chunks",
    "validate_result",
    "check_support",
    "export_markdown",
)


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return Ollama/OpenAI-compatible JSON schemas for allowed tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search_documents",
                "description": "按主题检索本地课程资料，返回最相关的分块与位置。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "非空中文或中英混合检索查询"},
                        "doc_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "可选，限定检索的文档 ID 列表",
                        },
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 10,
                            "description": "返回分块数量，1 到 10 的整数",
                        },
                    },
                    "required": ["query", "top_k"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_chunks",
                "description": "根据 chunk_id 列表读取完整分块原文与页码/段落位置。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chunk_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "description": "待读取的 chunk_id 列表",
                        }
                    },
                    "required": ["chunk_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "validate_result",
                "description": "校验结果中的引用存在性、数量约束与输出结构。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cited_chunk_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "expected_count": {"type": "integer", "minimum": 1},
                    },
                    "required": ["cited_chunk_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_support",
                "description": "校验生成结果中的关键断言是否被其引用分块原文实质支持（返回 supported/unsupported/uncertain）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string", "description": "待核验的中文断言文本"},
                        "chunk_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "description": "该断言引用的分块 chunk_id 列表",
                        },
                    },
                    "required": ["claim", "chunk_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "export_markdown",
                "description": "将已校验的结果导出为 Markdown 文件到专用输出目录。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_id": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["task_id", "content"],
                },
            },
        },
    ]
