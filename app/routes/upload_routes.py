"""
Upload Routes Blueprint for DevKnow.

Provides HTTP endpoints for ingesting knowledge files:
1. `POST /api/knowledge-base/upload`:
   Ingests structured Excel spreadsheets (.xlsx, .xls) containing rulebook scripts,
   function headers, and code definitions.
2. `POST /api/knowledge-base/upload-code-or-doc`:
   Ingests raw source code files (.py, .cs, .ts, .js) or markdown/text documentation (.md, .txt),
   parses them using Tree-sitter AST and LLM summarization, and stages them for human verification.
"""

import uuid
import logging
from flask import Blueprint, request
from werkzeug.utils import secure_filename

from app.utils.excel_validator import ExcelValidator
from app.services.excel_ingestion_service import ExcelIngestionService
from app.services.code_doc_ingestion_service import CodeDocIngestionService
from app.services.storage_service import storage_service
from app.utils.response_helper import success_response, error_response

upload_bp = Blueprint("upload", __name__)
logger = logging.getLogger("DevKnow.UploadRoutes")


def _stage_and_ingest_file(file_storage, is_excel: bool, author_notes: str = ""):
    """
    Stores the uploaded file via StorageService (`DEFAULT`, `AWS`, or `AZURE`), invokes the
    appropriate ingestion service, and cleans up temporary local files in cloud mode.
    """
    original_filename = secure_filename(file_storage.filename)
    unique_name = f"{uuid.uuid4().hex[:8]}_{original_filename}"

    try:
        with storage_service.prepare_uploaded_file(file_storage, unique_name) as (local_path, storage_url):
            logger.info(
                f"File staged for ingestion via [{storage_service.get_provider()}]: {storage_url}"
            )
            if is_excel:
                summary = ExcelIngestionService.ingest_excel_file(
                    file_path=local_path,
                    original_filename=original_filename,
                    storage_path=storage_url
                )
                default_ok_msg = (
                    f"File '{original_filename}' ingested successfully. "
                    f"{summary.get('successful_records', 0)} functions indexed."
                )
            else:
                summary = CodeDocIngestionService.ingest_code_or_doc_file(
                    file_path=local_path,
                    original_filename=original_filename,
                    author_notes=author_notes,
                    storage_path=storage_url
                )
                default_ok_msg = summary.get(
                    "message", f"File '{original_filename}' extracted and staged successfully."
                )

        if summary.get("success"):
            summary.setdefault("storage_url", storage_url)
            summary.setdefault("cloud_provider", storage_service.get_provider())
            return success_response(
                message=summary.get("message", default_ok_msg),
                status_code=200,
                **summary
            )
        return error_response(
            message=summary.get("error", "File ingestion failed"),
            status_code=400,
            **summary
        )
    except Exception as e:
        logger.exception(f"Error handling file upload '{original_filename}': {e}")
        return error_response(
            message=f"Upload processing error: {str(e)}",
            status_code=500
        )


@upload_bp.route("/knowledge-base/upload", methods=["POST"])
def upload_knowledge_base():
    """
    Handles Excel knowledge base workbook or code/doc uploads.
    """
    if "file" not in request.files:
        return error_response(message="No file part in request", status_code=400)

    file = request.files["file"]
    if file.filename == "":
        return error_response(message="No file selected", status_code=400)

    is_excel = ExcelValidator.allowed_file(file.filename)
    is_code_or_doc = CodeDocIngestionService.is_supported_file(file.filename)

    if not is_excel and not is_code_or_doc:
        return error_response(
            message="Invalid file extension. Supported formats: .xlsx, .xls, .py, .cs, .ts, .js, .jsx, .tsx, .java, .go, .cpp, .c, .md, .txt",
            status_code=400
        )

    author_notes = request.form.get("notes", "").strip() if not is_excel else ""
    return _stage_and_ingest_file(file, is_excel=is_excel, author_notes=author_notes)


@upload_bp.route("/knowledge-base/upload-code-or-doc", methods=["POST"])
def upload_code_or_doc():
    """
    Handles upload of source code files or developer documentation.
    """
    if "file" not in request.files:
        return error_response(message="No file attached in upload", status_code=400)

    file = request.files["file"]
    if file.filename == "":
        return error_response(message="No file selected", status_code=400)

    if not CodeDocIngestionService.is_supported_file(file.filename):
        return error_response(
            message="Unsupported file format. Supported: .py, .cs, .ts, .js, .jsx, .tsx, .java, .go, .cpp, .md, .txt",
            status_code=400
        )

    author_notes = request.form.get("notes", "").strip()
    return _stage_and_ingest_file(file, is_excel=False, author_notes=author_notes)
