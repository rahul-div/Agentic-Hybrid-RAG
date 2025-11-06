#!/usr/bin/env python3
"""
Hierarchical Document Ingestion Module
Handles structured document processing and vector ingestion for multi-tenant RAG system
"""

import json
import asyncio
from pathlib import Path
from typing import Dict, List, Optional
import logging
from dataclasses import dataclass

from tenant_data_ingestion_service import TenantDataIngestionService
from ingestion.chunker import ChunkingService
from ingestion.embedder import EmbeddingService

logger = logging.getLogger(__name__)


@dataclass
class HierarchicalSection:
    """Represents a hierarchical document section"""

    number: str
    title: str
    level: int
    content: str
    rel_dir: str
    metadata: Dict
    parent_sections: List[str]


class HierarchicalIngestionPipeline:
    """
    Pipeline for ingesting hierarchical documents into vector storage
    Optimized for section-aware chunking and contextual embedding
    """

    def __init__(self, ingestion_service: TenantDataIngestionService):
        self.ingestion_service = ingestion_service
        self.chunking_service = ChunkingService()
        self.embedding_service = EmbeddingService()

    async def process_hierarchical_document(
        self,
        processed_dir: Path,
        tenant_id: str,
        document_name: str,
        ingestion_options: Dict[str, bool],
    ) -> Dict:
        """
        Main entry point for hierarchical document processing
        """
        logger.info(
            f"Starting hierarchical ingestion for {document_name} - tenant {tenant_id}"
        )

        try:
            # 1. Load and validate manifest
            manifest = self._load_manifest(processed_dir)
            if not manifest:
                raise ValueError("Invalid or missing manifest.json")

            # 2. Process sections based on strategy
            if ingestion_options.get("vector_database", False):
                result = await self._vector_ingestion_pipeline(
                    processed_dir, manifest, tenant_id, document_name
                )
            else:
                raise ValueError("No ingestion method selected")

            logger.info(f"Completed hierarchical ingestion for {document_name}")
            return result

        except Exception as e:
            logger.error(f"Hierarchical ingestion failed for {document_name}: {str(e)}")
            raise

    def _load_manifest(self, processed_dir: Path) -> Optional[Dict]:
        """Load and validate manifest.json"""
        manifest_path = processed_dir / "manifest.json"

        if not manifest_path.exists():
            logger.error(f"Manifest not found: {manifest_path}")
            return None

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

            # Validate required fields
            if "sections" not in manifest:
                logger.error("Invalid manifest: missing 'sections' field")
                return None

            logger.info(f"Loaded manifest with {len(manifest['sections'])} sections")
            return manifest

        except Exception as e:
            logger.error(f"Failed to load manifest: {str(e)}")
            return None

    async def _vector_ingestion_pipeline(
        self, processed_dir: Path, manifest: Dict, tenant_id: str, document_name: str
    ) -> Dict:
        """
        Vector-only ingestion pipeline with hierarchical awareness
        """
        logger.info("Starting vector ingestion pipeline")

        # Statistics tracking
        stats = {
            "total_sections": len(manifest["sections"]),
            "processed_sections": 0,
            "total_chunks": 0,
            "successful_embeddings": 0,
            "failed_sections": [],
        }

        # Process each section
        for section_info in manifest["sections"]:
            try:
                # Load section content and metadata
                section = await self._load_section(processed_dir, section_info)
                if not section:
                    stats["failed_sections"].append(section_info["number"])
                    continue

                # Create hierarchical chunks
                chunks = await self._create_hierarchical_chunks(section, document_name)
                stats["total_chunks"] += len(chunks)

                # Ingest chunks to vector database
                successful_chunks = await self._ingest_vector_chunks(
                    chunks, tenant_id, section.level
                )
                stats["successful_embeddings"] += successful_chunks
                stats["processed_sections"] += 1

                logger.info(
                    f"Processed section {section.number}: {section.title} "
                    f"({len(chunks)} chunks, {successful_chunks} successful)"
                )

            except Exception as e:
                logger.error(
                    f"Failed to process section {section_info['number']}: {str(e)}"
                )
                stats["failed_sections"].append(section_info["number"])
                continue

        logger.info(f"Vector ingestion completed: {stats}")
        return stats

    async def _load_section(
        self, processed_dir: Path, section_info: Dict
    ) -> Optional[HierarchicalSection]:
        """Load section content and metadata"""
        try:
            section_dir = processed_dir / section_info["rel_dir"]
            index_md = section_dir / "index.md"
            meta_json = section_dir / "section_meta.json"

            if not index_md.exists() or not meta_json.exists():
                logger.warning(f"Missing files for section {section_info['number']}")
                return None

            # Load content
            content = index_md.read_text(encoding="utf-8")

            # Load metadata
            with open(meta_json, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            # Extract parent sections from number
            parent_sections = self._extract_parent_sections(section_info["number"])

            return HierarchicalSection(
                number=section_info["number"],
                title=section_info["title"],
                level=section_info["level"],
                content=content,
                rel_dir=section_info["rel_dir"],
                metadata=metadata,
                parent_sections=parent_sections,
            )

        except Exception as e:
            logger.error(f"Failed to load section {section_info['number']}: {str(e)}")
            return None

    def _extract_parent_sections(self, section_number: str) -> List[str]:
        """Extract parent section numbers from hierarchical numbering"""
        parts = section_number.split(".")
        parents = []

        for i in range(1, len(parts)):
            parent_num = ".".join(parts[:i])
            parents.append(parent_num)

        return parents

    async def _create_hierarchical_chunks(
        self, section: HierarchicalSection, document_name: str
    ) -> List[Dict]:
        """
        Create contextually aware chunks with hierarchical information
        """
        # Determine chunk size based on section level
        chunk_size = self._get_optimal_chunk_size(section.level)
        overlap = max(50, chunk_size // 8)  # 12.5% overlap, minimum 50 chars

        # Build hierarchical context
        context_prefix = self._build_context_prefix(section)

        # Create base chunks from content
        base_chunks = await self._chunk_content(section.content, chunk_size, overlap)

        # Enhance chunks with hierarchical metadata
        enhanced_chunks = []
        for i, chunk_text in enumerate(base_chunks):
            # Add context to chunk content
            contextual_content = f"{context_prefix}\n\n{chunk_text}"

            chunk_metadata = {
                "document_name": document_name,
                "section_number": section.number,
                "section_title": section.title,
                "hierarchy_level": section.level,
                "chunk_index": i,
                "total_chunks": len(base_chunks),
                "parent_sections": section.parent_sections,
                "document_position": {
                    "start_line": section.metadata.get("start_line"),
                    "end_line": section.metadata.get("end_line"),
                },
                "content_type": "hierarchical_section",
                "hierarchical_context": context_prefix,
                "chunk_size": len(contextual_content),
                "source_directory": section.rel_dir,
            }

            enhanced_chunks.append(
                {"content": contextual_content, "metadata": chunk_metadata}
            )

        return enhanced_chunks

    def _get_optimal_chunk_size(self, level: int) -> int:
        """Determine optimal chunk size based on hierarchical level"""
        if level == 1:
            return 1200  # Larger chunks for top-level sections (broader context)
        elif level == 2:
            return 800  # Medium chunks for subsections
        elif level == 3:
            return 600  # Smaller chunks for detailed subsections
        else:
            return 500  # Smallest chunks for deep sections

    def _build_context_prefix(self, section: HierarchicalSection) -> str:
        """Build hierarchical context string for chunk prefixing"""
        context_parts = []

        # Add parent context
        for parent_num in section.parent_sections:
            context_parts.append(f"Section {parent_num}")

        # Add current section context
        current_context = f"Section {section.number}: {section.title}"
        context_parts.append(current_context)

        return " > ".join(context_parts)

    async def _chunk_content(
        self, content: str, chunk_size: int, overlap: int
    ) -> List[str]:
        """Create base text chunks from content"""
        try:
            # Use existing chunking service
            chunks = await self.chunking_service.create_chunks(
                content, chunk_size=chunk_size, overlap=overlap
            )
            return [chunk.content for chunk in chunks]

        except Exception as e:
            logger.error(f"Chunking failed, using simple split: {str(e)}")
            # Fallback to simple text splitting
            return self._simple_text_split(content, chunk_size, overlap)

    def _simple_text_split(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """Simple text splitting fallback"""
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            # Try to break at sentence boundary
            if end < len(text):
                last_period = chunk.rfind(".")
                last_newline = chunk.rfind("\n")
                break_point = max(last_period, last_newline)

                if break_point > start + chunk_size // 2:
                    chunk = text[start : start + break_point + 1]
                    end = start + break_point + 1

            chunks.append(chunk.strip())
            start = end - overlap

            if start >= len(text):
                break

        return [chunk for chunk in chunks if chunk.strip()]

    async def _ingest_vector_chunks(
        self, chunks: List[Dict], tenant_id: str, section_level: int
    ) -> int:
        """
        Ingest chunks into vector database with batch processing
        """
        successful_count = 0
        batch_size = 10  # Process in batches to avoid memory issues

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            try:
                # Use existing ingestion service
                for chunk in batch:
                    success = await self.ingestion_service.ingest_chunk_to_vector_db(
                        tenant_id=tenant_id,
                        content=chunk["content"],
                        metadata=chunk["metadata"],
                    )

                    if success:
                        successful_count += 1

                # Rate limiting for large batches
                if len(batch) >= batch_size:
                    await asyncio.sleep(0.1)

            except Exception as e:
                logger.error(
                    f"Batch ingestion failed for batch {i // batch_size + 1}: {str(e)}"
                )
                continue

        return successful_count


class HierarchicalCLIHandler:
    """
    CLI interface for hierarchical document ingestion
    """

    def __init__(self, ingestion_service: TenantDataIngestionService):
        self.pipeline = HierarchicalIngestionPipeline(ingestion_service)

    async def handle_hierarchical_ingestion(
        self,
        tenant_id: str,
        processed_dir_path: str,
        document_name: str,
        ingestion_options: Dict[str, bool],
    ) -> Dict:
        """
        Handle CLI-based hierarchical ingestion request
        """
        processed_dir = Path(processed_dir_path)

        if not processed_dir.exists():
            raise FileNotFoundError(f"Processed directory not found: {processed_dir}")

        # Validate manifest exists
        manifest_path = processed_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No manifest.json found in {processed_dir}. "
                "Please run hierarchical_markdown_prep.py first."
            )

        # Process the hierarchical document
        result = await self.pipeline.process_hierarchical_document(
            processed_dir, tenant_id, document_name, ingestion_options
        )

        return result


# Integration function for existing system
async def ingest_hierarchical_document_vector_only(
    tenant_id: str,
    processed_dir_path: str,
    document_name: str,
    ingestion_service: TenantDataIngestionService,
) -> Dict:
    """
    Convenience function for vector-only hierarchical ingestion
    """
    handler = HierarchicalCLIHandler(ingestion_service)

    ingestion_options = {"vector_database": True, "knowledge_graph": False}

    return await handler.handle_hierarchical_ingestion(
        tenant_id, processed_dir_path, document_name, ingestion_options
    )
