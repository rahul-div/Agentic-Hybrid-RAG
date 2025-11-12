#!/usr/bin/env python3
"""
Hierarchical Ingestion API Client
Provides API client for hierarchical document ingestion that interfaces with the multi-tenant backend.
"""

import asyncio
import os
import json
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime

try:
    import httpx
except ImportError:
    print("Warning: httpx not installed. Install with: pip install httpx")
    raise

logger = logging.getLogger(__name__)


class HierarchicalIngestion:
    """API client for hierarchical document ingestion."""

    def __init__(
        self,
        tenant_id: str,
        api_base_url: str = "http://localhost:8000",
        jwt_token: Optional[str] = None,
    ):
        self.tenant_id = tenant_id
        self.api_base_url = api_base_url.rstrip("/")
        self.jwt_token = jwt_token
        self.client = httpx.AsyncClient(timeout=300.0)  # 5 minutes for processing

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.client.aclose()

    def _get_headers(self) -> Dict[str, str]:
        """Get headers with JWT token if available."""
        headers = {"Content-Type": "application/json"}
        if self.jwt_token:
            headers["Authorization"] = f"Bearer {self.jwt_token}"
        return headers

    def _build_hierarchy_path(self, section_id: str, section_title: str) -> str:
        """
        Build hierarchy path from section ID and title.

        Args:
            section_id: Section ID like "1.2.1"
            section_title: Section title

        Returns:
            Hierarchy path like "Section 1 > Section 1.2 > Section 1.2.1: Title"
        """
        if not section_id:
            return f"Section: {section_title}"

        parts = section_id.split(".")
        path_parts = []

        # Build progressive path: 1, 1.2, 1.2.1
        for i in range(len(parts)):
            partial_id = ".".join(parts[: i + 1])
            if i == len(parts) - 1:  # Last part includes title
                path_parts.append(f"Section {partial_id}: {section_title}")
            else:
                path_parts.append(f"Section {partial_id}")

        return " > ".join(path_parts)

    def _extract_parent_sections(self, section_id: str) -> List[str]:
        """
        Extract parent section IDs from section numbering.

        Args:
            section_id: Section ID like "1.2.1"

        Returns:
            List of parent IDs like ["1", "1.2"]
        """
        if not section_id or "." not in section_id:
            return []

        parts = section_id.split(".")
        parents = []

        for i in range(1, len(parts)):
            parent_id = ".".join(parts[:i])
            parents.append(parent_id)

        return parents

    async def ingest_hierarchical_document(
        self, processed_dir: str, document_title: str
    ) -> Dict[str, Any]:
        """
        Ingest a hierarchically processed document using the backend API.

        Args:
            processed_dir: Directory containing the hierarchically processed files
            document_title: Original document title

        Returns:
            Dictionary with ingestion results
        """
        try:
            start_time = datetime.utcnow()

            # Load the manifest to understand the structure
            manifest_path = os.path.join(processed_dir, "manifest.json")

            if not os.path.exists(manifest_path):
                return {
                    "success": False,
                    "error": f"Manifest file not found at {manifest_path}",
                }

            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

            # Load section metadata from manifest or separate file
            section_metadata = {"sections": []}
            section_meta_path = os.path.join(processed_dir, "section_meta.json")

            if os.path.exists(section_meta_path):
                # Use existing section metadata file
                with open(section_meta_path, "r", encoding="utf-8") as f:
                    section_metadata = json.load(f)
            else:
                # Generate section metadata from manifest
                section_metadata["sections"] = []
                for section in manifest.get("sections", []):
                    section_metadata["sections"].append(
                        {
                            "id": section.get("number", ""),
                            "title": section.get("title", ""),
                            "level": section.get("level", 1),
                            "file": section.get("index_md", ""),
                            "parent": None,  # Could be derived from hierarchy
                            "children": [],  # Could be derived from hierarchy
                            "hierarchy_path": f"Section {section.get('number', '')}",
                            "type": "content",
                            "word_count": 0,  # Will be calculated from content
                        }
                    )

            # Prepare hierarchical chunks for ingestion
            hierarchical_chunks = []
            total_sections = 0

            print(
                f"📋 Processing {len(section_metadata.get('sections', []))} sections..."
            )

            for section_info in section_metadata.get("sections", []):
                section_file = section_info.get("file")
                if not section_file:
                    print(f"⚠️  Section {section_info.get('id')} has no file")
                    continue

                section_path = os.path.join(processed_dir, section_file)
                if not os.path.exists(section_path):
                    print(f"⚠️  Section file not found: {section_path}")
                    continue

                print(f"✅ Processing section {section_info.get('id')}: {section_file}")

                # Read section content
                with open(section_path, "r", encoding="utf-8") as f:
                    section_content = f.read()

                # Calculate word count
                word_count = len(section_content.split())

                # Update section metadata with actual word count
                section_info["word_count"] = word_count

                # Build proper hierarchy path from section ID
                section_id = section_info.get("id", "")
                section_title = section_info.get("title", "")
                section_level = section_info.get("level", 1)

                # Build hierarchy path: "Section 1 > Section 1.1 > Section 1.1.1: Title"
                hierarchy_path = self._build_hierarchy_path(section_id, section_title)

                # Extract parent sections from section ID (e.g., "1.2.1" -> ["1", "1.2"])
                parent_sections = self._extract_parent_sections(section_id)

                # Create enhanced hierarchical chunk with sophisticated metadata
                chunk = {
                    "content": section_content,
                    "metadata": {
                        "section_id": section_id,
                        "title": section_title,
                        "level": section_level,
                        "parent_sections": parent_sections,  # List of parent section IDs
                        "parent_section": section_info.get(
                            "parent"
                        ),  # Keep for backward compatibility
                        "children_sections": section_info.get("children", []),
                        "hierarchy_path": hierarchy_path,  # Enhanced hierarchy path
                        "section_type": section_info.get("type", "content"),
                        "word_count": word_count,
                        "character_count": len(section_content),
                        "source_document": document_title,
                        "ingestion_type": "hierarchical_sophisticated",
                        "processed_at": datetime.utcnow().isoformat(),
                        "file_path": section_info.get("file", ""),
                        "original_metadata": {
                            "hierarchy_level": section_level,
                            "section_number": section_id,
                            "content_length": len(section_content),
                            "estimated_reading_time": max(
                                1, word_count // 200
                            ),  # minutes
                        },
                    },
                }
                hierarchical_chunks.append(chunk)
                total_sections += 1

            print(
                f"📊 Created {len(hierarchical_chunks)} sophisticated hierarchical chunks"
            )

            if not hierarchical_chunks:
                return {"success": False, "error": "No hierarchical chunks created"}

            # Call the backend API for hierarchical ingestion
            payload = {
                "tenant_id": self.tenant_id,
                "document_title": document_title,
                "hierarchical_chunks": hierarchical_chunks,
                "manifest": manifest,
                "processing_metadata": {
                    "total_sections": total_sections,
                    "processed_at": start_time.isoformat(),
                    "hierarchy_depth": max(
                        chunk["metadata"]["level"] for chunk in hierarchical_chunks
                    ),
                    "ingestion_type": "hierarchical",
                },
            }

            # Make API call to hierarchical ingestion endpoint
            endpoint_url = f"{self.api_base_url}/documents/hierarchical"
            print(f"🌐 Making API call to: {endpoint_url}")
            print(f"📊 Payload: {total_sections} chunks, tenant: {self.tenant_id}")

            response = await self.client.post(
                endpoint_url,
                headers=self._get_headers(),
                json=payload,
            )

            print(f"📡 Response status: {response.status_code}")

            processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000

            if response.status_code == 200:
                result = response.json()
                print(f"✅ API call successful: {result}")
                return {
                    "success": True,
                    "document_id": result.get(
                        "document_id",
                        f"hierarchical_{self.tenant_id}_{int(start_time.timestamp())}",
                    ),
                    "filename": document_title,
                    "sections_processed": total_sections,
                    "chunks_created": result.get("chunks_created", total_sections),
                    "processing_time_ms": processing_time,
                    "vector_stored": result.get("vector_stored", True),
                    "hierarchical_stored": result.get("hierarchical_stored", True),
                    "tenant_id": self.tenant_id,
                    "ingestion_type": "hierarchical",
                }
            else:
                print(f"❌ API call failed with status {response.status_code}")
                try:
                    error_response = response.json()
                    print(f"❌ Error response: {error_response}")
                    error_detail = error_response.get(
                        "detail",
                        f"Hierarchical ingestion failed: {response.status_code}",
                    )
                except Exception:
                    error_detail = f"Hierarchical ingestion failed: {response.status_code} - {response.text}"
                    print(f"❌ Raw error response: {response.text}")
                return {"success": False, "error": error_detail}

        except Exception as e:
            logger.error(f"Hierarchical ingestion error: {e}")
            return {"success": False, "error": str(e)}

    async def ingest_hierarchical_chunks_direct(
        self, chunks: List[Dict[str, Any]], document_title: str
    ) -> Dict[str, Any]:
        """
        Directly ingest hierarchical chunks without file processing.

        Args:
            chunks: List of hierarchical chunks to ingest
            document_title: Document title

        Returns:
            Dictionary with ingestion results
        """
        try:
            start_time = datetime.utcnow()

            payload = {
                "tenant_id": self.tenant_id,
                "document_title": document_title,
                "hierarchical_chunks": chunks,
                "processing_metadata": {
                    "total_sections": len(chunks),
                    "processed_at": start_time.isoformat(),
                    "hierarchy_depth": max(
                        chunk.get("metadata", {}).get("level", 1) for chunk in chunks
                    ),
                    "ingestion_type": "hierarchical_direct",
                },
            }

            response = await self.client.post(
                f"{self.api_base_url}/documents/hierarchical",
                headers=self._get_headers(),
                json=payload,
            )

            processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000

            if response.status_code == 200:
                result = response.json()
                return {
                    "success": True,
                    "document_id": result.get("document_id"),
                    "chunks_created": result.get("chunks_created", len(chunks)),
                    "processing_time_ms": processing_time,
                    "vector_stored": result.get("vector_stored", True),
                    "hierarchical_stored": result.get("hierarchical_stored", True),
                }
            else:
                error_detail = response.json().get(
                    "detail",
                    f"Direct hierarchical ingestion failed: {response.status_code}",
                )
                return {"success": False, "error": error_detail}

        except Exception as e:
            logger.error(f"Direct hierarchical ingestion error: {e}")
            return {"success": False, "error": str(e)}
