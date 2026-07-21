# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Pydantic models for MCP tool I/O, grouped by domain, re-exported here as
single import surface. Class docstrings + ``Field(description=...)`` ship in
JSON Schema — omit description when name + type say everything.
"""

from __future__ import annotations

from polarion_mcp.models.attachments import (
    Attachment,
    AttachmentsCreateResult,
    DocumentAttachmentSpec,
    TestRecordAttachmentSpec,
    WorkItemAttachmentSpec,
)
from polarion_mcp.models.comments import (
    Comment,
    CommentsCreateResult,
    CommentSpec,
    CommentUpdateResult,
    WorkItemCommentSpec,
)
from polarion_mcp.models.common import (
    MAX_BODY_HTML_LEN,
    JsonValue,
    PaginatedResult,
)
from polarion_mcp.models.documents import (
    DocumentCopyResult,
    DocumentCreateResult,
    DocumentDetail,
    DocumentPart,
    DocumentReadResult,
    DocumentSummary,
    DocumentUpdateResult,
)
from polarion_mcp.models.enum import EnumOption
from polarion_mcp.models.links import (
    WorkItemLink,
    WorkItemLinkRef,
    WorkItemLinksCreateResult,
    WorkItemLinksDeleteResult,
    WorkItemLinkSpec,
    WorkItemLinkUpdateResult,
    WorkItemLinkUpdateSpec,
)
from polarion_mcp.models.projects import ProjectSummary
from polarion_mcp.models.recipes import (
    HtmlRecipeGallery,
    SqlRecipeGallery,
)
from polarion_mcp.models.test_runs import (
    TestRecordCreateSpec,
    TestRecordDetail,
    TestRecordsCreateResult,
    TestRecordSummary,
    TestRecordsUpdateResult,
    TestRecordUpdateSpec,
    TestRunCreateSpec,
    TestRunDetail,
    TestRunsCreateResult,
    TestRunSummary,
    TestRunsUpdateResult,
    TestRunUpdateSpec,
)
from polarion_mcp.models.work_items import (
    Hyperlink,
    WorkItemCreateSpec,
    WorkItemDetail,
    WorkItemMoveResult,
    WorkItemRead,
    WorkItemsCreateResult,
    WorkItemSummary,
    WorkItemsUpdateResult,
    WorkItemUpdateSpec,
)

__all__: list[str] = [
    "MAX_BODY_HTML_LEN",
    "Attachment",
    "AttachmentsCreateResult",
    "Comment",
    "CommentSpec",
    "CommentUpdateResult",
    "CommentsCreateResult",
    "DocumentAttachmentSpec",
    "DocumentCopyResult",
    "DocumentCreateResult",
    "DocumentDetail",
    "DocumentPart",
    "DocumentReadResult",
    "DocumentSummary",
    "DocumentUpdateResult",
    "EnumOption",
    "HtmlRecipeGallery",
    "Hyperlink",
    "JsonValue",
    "PaginatedResult",
    "ProjectSummary",
    "SqlRecipeGallery",
    "TestRecordAttachmentSpec",
    "TestRecordCreateSpec",
    "TestRecordDetail",
    "TestRecordSummary",
    "TestRecordUpdateSpec",
    "TestRecordsCreateResult",
    "TestRecordsUpdateResult",
    "TestRunCreateSpec",
    "TestRunDetail",
    "TestRunSummary",
    "TestRunUpdateSpec",
    "TestRunsCreateResult",
    "TestRunsUpdateResult",
    "WorkItemAttachmentSpec",
    "WorkItemCommentSpec",
    "WorkItemCreateSpec",
    "WorkItemDetail",
    "WorkItemLink",
    "WorkItemLinkRef",
    "WorkItemLinkSpec",
    "WorkItemLinkUpdateResult",
    "WorkItemLinkUpdateSpec",
    "WorkItemLinksCreateResult",
    "WorkItemLinksDeleteResult",
    "WorkItemMoveResult",
    "WorkItemRead",
    "WorkItemSummary",
    "WorkItemUpdateSpec",
    "WorkItemsCreateResult",
    "WorkItemsUpdateResult",
]
