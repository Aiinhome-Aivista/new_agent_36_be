"""
Cloud & Local File Storage Service for DevKnow (DEFAULT / AWS S3 / Azure Blob).

Provides a unified file storage abstraction controlled by `Config.CLOUD_PROVIDER`:
1. DEFAULT / LOCAL: Stores uploads on disk under `Config.UPLOAD_PATH`.
2. AWS (S3): Signs requests with AWS Signature Version 4 (`AWS4-HMAC-SHA256`) via
   `requests` and organizes objects under `AWS_S3_BASE_FOLDER/AWS_S3_AGENT_FOLDER/...`.
3. AZURE (Blob Storage): Authenticates via SharedKey (`x-ms-version: 2021-08-06`) or SAS
   from `AZURE_STORAGE_CONNECTION_STRING` into `AZURE_CONTAINER_NAME`.

In cloud modes (`AWS` / `AZURE`), temporary local files used during synchronous or
background ingestion parsing are removed automatically once uploaded and processed, while
the cloud URL is persisted in `KnowledgeBaseFile.file_path`.
"""

import os
import re
import hmac
import shutil
import base64
import hashlib
import logging
import tempfile
import mimetypes
import datetime
import email.utils
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Iterator, Union
from urllib.parse import quote, unquote, urlparse

import requests

from app.config import Config

logger = logging.getLogger("DevKnow.Storage")


class StorageService:
    """
    Singleton storage backend supporting local filesystem, AWS S3, and Azure Blob Storage.
    Uses Python stdlib cryptography + `requests` so zero external cloud SDKs are required.
    """

    _instance: Optional["StorageService"] = None
    _AZURE_API_VERSION = "2021-08-06"

    @classmethod
    def get_instance(cls) -> "StorageService":
        """Returns the shared singleton StorageService instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._azure_verified_containers: set = set()

    @classmethod
    def get_provider(cls) -> str:
        """Returns normalized active storage provider ('DEFAULT', 'AWS', or 'AZURE')."""
        raw = (getattr(Config, "CLOUD_PROVIDER", "DEFAULT") or "DEFAULT").strip().upper()
        if raw in ("DEFAULT", "LOCAL", "DISK"):
            return "DEFAULT"
        if raw in ("AWS", "S3", "AWS_S3"):
            return "AWS"
        if raw in ("AZURE", "AZURE_BLOB", "AZURE_STORAGE"):
            return "AZURE"
        logger.warning(f"Unsupported CLOUD_PROVIDER '{raw}'; defaulting to DEFAULT.")
        return "DEFAULT"

    @classmethod
    def is_cloud_mode(cls) -> bool:
        """True when active CLOUD_PROVIDER uploads to AWS S3 or Azure Blob Storage."""
        return cls.get_provider() in ("AWS", "AZURE")

    @staticmethod
    def _join_key(*parts: Optional[str]) -> str:
        cleaned = [str(p).strip().strip("/\\").replace("\\", "/") for p in parts if p and str(p).strip("/\\")]
        return "/".join(cleaned)

    @staticmethod
    def _guess_content_type(filename: str) -> str:
        ctype, _ = mimetypes.guess_type(filename)
        return ctype or "application/octet-stream"

    # ── AWS S3 REST API (SigV4) ───────────────────────────────────────────────

    @staticmethod
    def _aws_configured() -> bool:
        return bool(
            (getattr(Config, "AWS_ACCESS_KEY_ID", "") or "").strip()
            and (getattr(Config, "AWS_SECRET_ACCESS_KEY", "") or "").strip()
            and (getattr(Config, "AWS_S3_BUCKET_NAME", "") or "").strip()
        )

    @classmethod
    def build_s3_key(cls, object_name: str) -> str:
        """Builds full S3 object key under `AWS_S3_BASE_FOLDER/AWS_S3_AGENT_FOLDER`."""
        return cls._join_key(
            getattr(Config, "AWS_S3_BASE_FOLDER", ""),
            getattr(Config, "AWS_S3_AGENT_FOLDER", ""),
            object_name,
        )

    @staticmethod
    def _s3_host(bucket: str, region: str) -> str:
        return f"{bucket}.s3.{region}.amazonaws.com"

    @classmethod
    def _s3_object_url(cls, bucket: str, region: str, object_key: str) -> str:
        encoded = quote(object_key.lstrip("/"), safe="/~-._")
        return f"https://{cls._s3_host(bucket, region)}/{encoded}"

    @staticmethod
    def _sign_s3_headers(
        method: str,
        host: str,
        canonical_uri: str,
        region: str,
        access_key: str,
        secret_key: str,
        payload: bytes = b"",
    ) -> Dict[str, str]:
        now = datetime.datetime.now(datetime.timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")
        payload_hash = hashlib.sha256(payload).hexdigest()

        canonical_headers = (
            f"host:{host}\n"
            f"x-amz-content-sha256:{payload_hash}\n"
            f"x-amz-date:{amz_date}\n"
        )
        signed_headers = "host;x-amz-content-sha256;x-amz-date"
        canonical_request = (
            f"{method}\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
        )

        credential_scope = f"{date_stamp}/{region}/s3/aws4_request"
        string_to_sign = (
            f"AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n"
            f"{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
        )

        k_date = hmac.new(("AWS4" + secret_key).encode("utf-8"), date_stamp.encode("utf-8"), hashlib.sha256).digest()
        k_region = hmac.new(k_date, region.encode("utf-8"), hashlib.sha256).digest()
        k_service = hmac.new(k_region, b"s3", hashlib.sha256).digest()
        k_signing = hmac.new(k_service, b"aws4_request", hashlib.sha256).digest()
        signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

        return {
            "Host": host,
            "x-amz-date": amz_date,
            "x-amz-content-sha256": payload_hash,
            "Authorization": (
                f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
                f"SignedHeaders={signed_headers}, Signature={signature}"
            ),
        }

    def _s3_request(
        self,
        method: str,
        object_key: str,
        data: bytes = b"",
        content_type: Optional[str] = None,
        bucket_override: Optional[str] = None,
    ) -> Tuple[requests.Response, str]:
        if not self._aws_configured():
            raise RuntimeError(
                "AWS S3 credentials or bucket missing (check AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_S3_BUCKET_NAME)."
            )

        bucket = (bucket_override or Config.AWS_S3_BUCKET_NAME).strip()
        region = (Config.AWS_DEFAULT_REGION or "us-east-1").strip()
        access_key = Config.AWS_ACCESS_KEY_ID.strip()
        secret_key = Config.AWS_SECRET_ACCESS_KEY.strip()

        clean_key = object_key.lstrip("/")
        canonical_uri = "/" + quote(clean_key, safe="/~-._")
        host = self._s3_host(bucket, region)
        url = f"https://{host}{canonical_uri}"

        headers = self._sign_s3_headers(
            method=method,
            host=host,
            canonical_uri=canonical_uri,
            region=region,
            access_key=access_key,
            secret_key=secret_key,
            payload=data,
        )
        if content_type and method == "PUT":
            headers["Content-Type"] = content_type

        resp = requests.request(
            method=method,
            url=url,
            headers=headers,
            data=data if method == "PUT" else None,
            timeout=60,
        )
        return resp, url

    def _resolve_s3_target(self, storage_ref: str) -> Tuple[str, str]:
        default_bucket = (Config.AWS_S3_BUCKET_NAME or "").strip()
        if storage_ref.startswith("s3://"):
            parsed = urlparse(storage_ref)
            return parsed.netloc or default_bucket, unquote(parsed.path.lstrip("/"))
        if storage_ref.startswith("http://") or storage_ref.startswith("https://"):
            parsed = urlparse(storage_ref)
            host_bucket = parsed.netloc.split(".s3", 1)[0]
            return host_bucket or default_bucket, unquote(parsed.path.lstrip("/"))
        return default_bucket, self.build_s3_key(storage_ref)

    def _upload_s3(self, data: bytes, object_name: str, content_type: Optional[str] = None) -> str:
        object_key = self.build_s3_key(object_name)
        ctype = content_type or self._guess_content_type(object_name)
        resp, url = self._s3_request("PUT", object_key, data=data, content_type=ctype)
        if resp.status_code not in (200, 201, 204):
            raise RuntimeError(f"AWS S3 upload failed: HTTP {resp.status_code} - {resp.text[:300]}")
        logger.info(f"Uploaded object to AWS S3: {url}")
        return url

    def _download_s3(self, storage_ref: str) -> bytes:
        bucket, key = self._resolve_s3_target(storage_ref)
        resp, _ = self._s3_request("GET", key, bucket_override=bucket)
        if resp.status_code != 200:
            raise RuntimeError(f"AWS S3 download failed: HTTP {resp.status_code} - {resp.text[:300]}")
        return resp.content

    def _delete_s3(self, storage_ref: str) -> bool:
        bucket, key = self._resolve_s3_target(storage_ref)
        resp, _ = self._s3_request("DELETE", key, bucket_override=bucket)
        return resp.status_code in (200, 204, 404)

    # ── Azure Blob Storage REST API (SharedKey / SAS) ─────────────────────────

    @staticmethod
    def _parse_azure_connection_string(conn_str: str) -> Dict[str, str]:
        parts: Dict[str, str] = {}
        for segment in (conn_str or "").split(";"):
            seg = segment.strip()
            if "=" in seg:
                k, v = seg.split("=", 1)
                parts[k.strip()] = v.strip()

        protocol = parts.get("DefaultEndpointsProtocol", "https")
        account_name = parts.get("AccountName", "")
        account_key = parts.get("AccountKey", "")
        suffix = parts.get("EndpointSuffix", "core.windows.net")
        sas_token = parts.get("SharedAccessSignature", "").lstrip("?")
        blob_endpoint = parts.get("BlobEndpoint", "").rstrip("/")

        if not blob_endpoint and account_name:
            blob_endpoint = f"{protocol}://{account_name}.blob.{suffix}"

        return {
            "account_name": account_name,
            "account_key": account_key,
            "blob_endpoint": blob_endpoint,
            "sas_token": sas_token,
        }

    def _azure_blob_config(self) -> Dict[str, str]:
        conn_str = (getattr(Config, "AZURE_STORAGE_CONNECTION_STRING", "") or "").strip()
        if not conn_str:
            raise RuntimeError("AZURE_STORAGE_CONNECTION_STRING is empty in .env for CLOUD_PROVIDER=AZURE.")
        parsed = self._parse_azure_connection_string(conn_str)
        if not parsed["blob_endpoint"] or (not parsed["account_key"] and not parsed["sas_token"]):
            raise RuntimeError(
                "Invalid AZURE_STORAGE_CONNECTION_STRING: requires AccountName + AccountKey (or BlobEndpoint + SharedAccessSignature)."
            )
        container = (getattr(Config, "AZURE_CONTAINER_NAME", "") or "agent-36").strip().strip("/").lower()
        parsed["container"] = re.sub(r"[^a-z0-9-]+", "-", container).strip("-") or "agent-36"
        return parsed

    @classmethod
    def _sign_azure_headers(
        cls,
        method: str,
        account_name: str,
        account_key: str,
        uri_path: str,
        query_params: Optional[Dict[str, str]] = None,
        content_length: str = "",
        content_type: str = "",
        extra_ms_headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, str]:
        ms_date = email.utils.formatdate(usegmt=True)
        ms_headers: Dict[str, str] = {
            "x-ms-date": ms_date,
            "x-ms-version": cls._AZURE_API_VERSION,
        }
        if extra_ms_headers:
            for k, v in extra_ms_headers.items():
                ms_headers[k.lower()] = v.strip()

        canon_headers = "".join(f"{k}:{ms_headers[k]}\n" for k in sorted(ms_headers))
        canon_resource = f"/{account_name}{uri_path}"
        if query_params:
            for qk in sorted(query_params):
                canon_resource += f"\n{qk.lower()}:{query_params[qk]}"

        std_headers = "\n".join([
            method,
            "",
            "",
            content_length,
            "",
            content_type,
            "",
            "",
            "",
            "",
            "",
            "",
        ])
        string_to_sign = f"{std_headers}\n{canon_headers}{canon_resource}"
        decoded_key = base64.b64decode(account_key)
        sig = base64.b64encode(
            hmac.new(decoded_key, string_to_sign.encode("utf-8"), hashlib.sha256).digest()
        ).decode("utf-8")

        headers: Dict[str, str] = {
            "x-ms-date": ms_date,
            "x-ms-version": cls._AZURE_API_VERSION,
            "Authorization": f"SharedKey {account_name}:{sig}",
        }
        if extra_ms_headers:
            headers.update(extra_ms_headers)
        if content_type:
            headers["Content-Type"] = content_type
        if content_length:
            headers["Content-Length"] = content_length
        return headers

    def _azure_request(
        self,
        method: str,
        blob_cfg: Dict[str, str],
        uri_path: str,
        query_params: Optional[Dict[str, str]] = None,
        data: Optional[bytes] = None,
        content_type: str = "",
        extra_ms_headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[requests.Response, str]:
        clean_url = f"{blob_cfg['blob_endpoint']}{uri_path}"
        request_url = clean_url
        if query_params:
            q_str = "&".join(f"{quote(k)}={quote(v)}" for k, v in query_params.items())
            request_url = f"{clean_url}?{q_str}"

        content_length = str(len(data)) if (method == "PUT" and data is not None) else ""

        if blob_cfg["sas_token"]:
            sep = "&" if "?" in request_url else "?"
            request_url = f"{request_url}{sep}{blob_cfg['sas_token']}"
            headers: Dict[str, str] = {"x-ms-version": self._AZURE_API_VERSION}
            if extra_ms_headers:
                headers.update(extra_ms_headers)
            if content_type:
                headers["Content-Type"] = content_type
            if content_length:
                headers["Content-Length"] = content_length
        else:
            headers = self._sign_azure_headers(
                method=method,
                account_name=blob_cfg["account_name"],
                account_key=blob_cfg["account_key"],
                uri_path=uri_path,
                query_params=query_params,
                content_length=content_length,
                content_type=content_type,
                extra_ms_headers=extra_ms_headers,
            )

        resp = requests.request(
            method=method,
            url=request_url,
            headers=headers,
            data=data if method == "PUT" else None,
            timeout=60,
        )
        return resp, clean_url

    def _ensure_azure_container(self, blob_cfg: Dict[str, str]) -> None:
        container = blob_cfg["container"]
        cache_key = f"{blob_cfg['blob_endpoint']}/{container}"
        if cache_key in self._azure_verified_containers:
            return

        resp, _ = self._azure_request(
            method="PUT",
            blob_cfg=blob_cfg,
            uri_path=f"/{container}",
            query_params={"restype": "container"},
            data=b"",
        )
        if resp.status_code in (200, 201, 202, 409):
            self._azure_verified_containers.add(cache_key)
            return
        raise RuntimeError(f"Azure Blob container init failed: HTTP {resp.status_code} - {resp.text[:300]}")

    def _resolve_azure_target(self, storage_ref: str, blob_cfg: Dict[str, str]) -> str:
        if storage_ref.startswith("http://") or storage_ref.startswith("https://"):
            raw_path = unquote(urlparse(storage_ref).path.lstrip("/"))
            return "/" + quote(raw_path, safe="/~-._")
        if storage_ref.startswith("azblob://"):
            parsed = urlparse(storage_ref)
            raw_path = unquote(parsed.path.lstrip("/"))
            return f"/{parsed.netloc}/{quote(raw_path, safe='/~-._')}"
        clean_blob = self._join_key(storage_ref)
        return f"/{blob_cfg['container']}/{quote(clean_blob, safe='/~-._')}"

    def _upload_azure(self, data: bytes, object_name: str, content_type: Optional[str] = None) -> str:
        blob_cfg = self._azure_blob_config()
        self._ensure_azure_container(blob_cfg)
        clean_blob = self._join_key(object_name)
        uri_path = f"/{blob_cfg['container']}/{quote(clean_blob, safe='/~-._')}"
        ctype = content_type or self._guess_content_type(clean_blob)
        resp, clean_url = self._azure_request(
            method="PUT",
            blob_cfg=blob_cfg,
            uri_path=uri_path,
            data=data,
            content_type=ctype,
            extra_ms_headers={"x-ms-blob-type": "BlockBlob"},
        )
        if resp.status_code not in (200, 201):
            raise RuntimeError(f"Azure Blob upload failed: HTTP {resp.status_code} - {resp.text[:300]}")
        logger.info(f"Uploaded blob to Azure Storage: {clean_url}")
        return clean_url

    def _download_azure(self, storage_ref: str) -> bytes:
        blob_cfg = self._azure_blob_config()
        uri_path = self._resolve_azure_target(storage_ref, blob_cfg)
        resp, _ = self._azure_request("GET", blob_cfg=blob_cfg, uri_path=uri_path)
        if resp.status_code != 200:
            raise RuntimeError(f"Azure Blob download failed: HTTP {resp.status_code} - {resp.text[:300]}")
        return resp.content

    def _delete_azure(self, storage_ref: str) -> bool:
        blob_cfg = self._azure_blob_config()
        uri_path = self._resolve_azure_target(storage_ref, blob_cfg)
        resp, _ = self._azure_request("DELETE", blob_cfg=blob_cfg, uri_path=uri_path)
        return resp.status_code in (200, 202, 204, 404)

    # ── Local Disk Storage (`DEFAULT`) ────────────────────────────────────────

    @staticmethod
    def _resolve_local_path(object_name: str) -> Path:
        base = Config.UPLOAD_PATH.resolve()
        candidate = (base / object_name.lstrip("/\\")).resolve()
        if os.path.commonpath([str(base), str(candidate)]) != str(base):
            raise ValueError(f"Unsafe upload object path outside UPLOAD_PATH: '{object_name}'")
        return candidate

    def _upload_local(self, data: bytes, object_name: str) -> str:
        dest = self._resolve_local_path(object_name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return str(dest)

    # ── Unified Public Interface ──────────────────────────────────────────────

    def upload_bytes(
        self,
        data: bytes,
        object_name: str,
        content_type: Optional[str] = None,
    ) -> str:
        """Uploads raw bytes to the active storage backend and returns the stored path/URL."""
        provider = self.get_provider()
        if provider == "AWS":
            return self._upload_s3(data, object_name, content_type=content_type)
        if provider == "AZURE":
            return self._upload_azure(data, object_name, content_type=content_type)
        return self._upload_local(data, object_name)

    def upload_file(
        self,
        local_path: Union[str, Path],
        object_name: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> str:
        """Uploads an existing local file to cloud storage, or ensures/returns its local path in DEFAULT mode."""
        src = Path(local_path)
        target_name = object_name or src.name
        if not self.is_cloud_mode():
            dest = self._resolve_local_path(target_name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src.resolve() != dest:
                shutil.copy2(src, dest)
            return str(dest)

        data = src.read_bytes()
        return self.upload_bytes(data, target_name, content_type=content_type or self._guess_content_type(src.name))

    def download_file(
        self,
        storage_ref: str,
        dest_path: Optional[Union[str, Path]] = None,
    ) -> bytes:
        """Downloads content from local disk, AWS S3, or Azure Blob Storage."""
        if storage_ref.startswith("s3://") or ".s3." in storage_ref or ".s3.amazonaws.com" in storage_ref:
            content = self._download_s3(storage_ref)
        elif storage_ref.startswith("azblob://") or ".blob." in storage_ref:
            content = self._download_azure(storage_ref)
        else:
            provider = self.get_provider()
            if provider == "AWS" and not os.path.exists(storage_ref):
                content = self._download_s3(storage_ref)
            elif provider == "AZURE" and not os.path.exists(storage_ref):
                content = self._download_azure(storage_ref)
            else:
                content = Path(storage_ref).read_bytes()

        if dest_path:
            out = Path(dest_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(content)
        return content

    def delete_file(self, storage_ref: str) -> bool:
        """Deletes a stored file from local disk, AWS S3, or Azure Blob Storage."""
        if not storage_ref:
            return False
        try:
            if storage_ref.startswith("s3://") or ".s3." in storage_ref or ".s3.amazonaws.com" in storage_ref:
                return self._delete_s3(storage_ref)
            if storage_ref.startswith("azblob://") or ".blob." in storage_ref:
                return self._delete_azure(storage_ref)

            provider = self.get_provider()
            if provider == "AWS" and not os.path.exists(storage_ref):
                return self._delete_s3(storage_ref)
            if provider == "AZURE" and not os.path.exists(storage_ref):
                return self._delete_azure(storage_ref)

            p = Path(storage_ref)
            if p.exists():
                p.unlink()
            return True
        except Exception as e:
            logger.warning(f"Storage delete notice for '{storage_ref}': {e}")
            return False

    @contextmanager
    def prepare_uploaded_file(self, file_storage: Any, object_name: str) -> Iterator[Tuple[str, str]]:
        """
        Context manager for Flask FileStorage uploads.

        - `DEFAULT` mode: saves directly to `Config.UPLOAD_PATH/<object_name>`, yields
          `(local_path, local_path)`, and preserves the saved file on disk.
        - `AWS` / `AZURE` mode: writes to a temporary local file for parsing (`pandas`,
          `Tree-sitter`), uploads it to cloud storage returning `(temp_path, cloud_url)`,
          and cleans up the temporary local file when the block exits.
        """
        if not self.is_cloud_mode():
            Config.ensure_directories()
            dest = self._resolve_local_path(object_name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            file_storage.save(str(dest))
            yield str(dest), str(dest)
            return

        tmp_dir = Path(tempfile.mkdtemp(prefix="devknow_up_"))
        tmp_path = tmp_dir / Path(object_name).name
        try:
            file_storage.save(str(tmp_path))
            cloud_url = self.upload_file(tmp_path, object_name=object_name)
            yield str(tmp_path), cloud_url
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def stage_codebase_archive(
        self,
        file_storage: Any,
        archive_key: str,
        max_size_mb: float,
    ) -> Tuple[Path, str, float]:
        """
        Saves an uploaded codebase `.zip` locally (in `UPLOAD_PATH` when `DEFAULT`, or in
        a temp directory when `AWS`/`AZURE`), validates size <= `max_size_mb`, and uploads
        to cloud storage when cloud mode is enabled.
        Returns `(local_zip_path, storage_ref, size_mb)`.
        """
        if not self.is_cloud_mode():
            Config.ensure_directories()
            local_path = self._resolve_local_path(Path(archive_key).name)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            file_storage.save(str(local_path))
            size_mb = local_path.stat().st_size / (1024 * 1024)
            if size_mb > max_size_mb:
                local_path.unlink(missing_ok=True)
                raise ValueError(f"Archive too large ({size_mb:.1f} MB). Maximum allowed: {max_size_mb} MB.")
            return local_path, str(local_path), size_mb

        tmp_dir = Path(tempfile.mkdtemp(prefix="devknow_zip_"))
        local_path = tmp_dir / Path(archive_key).name
        try:
            file_storage.save(str(local_path))
            size_mb = local_path.stat().st_size / (1024 * 1024)
            if size_mb > max_size_mb:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise ValueError(f"Archive too large ({size_mb:.1f} MB). Maximum allowed: {max_size_mb} MB.")
            storage_url = self.upload_file(local_path, object_name=archive_key, content_type="application/zip")
            return local_path, storage_url, size_mb
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise


storage_service = StorageService.get_instance()
