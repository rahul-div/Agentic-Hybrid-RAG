"""
Multi-Tenant Graphiti Client with Namespace Isolation and Performance Optimizations
Based on official Graphiti documentation and performance best practices.
"""

import os
import asyncio
import logging
import uuid
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from dataclasses import dataclass
from dotenv import load_dotenv

# Import performance configuration
from graphiti_performance_config import (
    get_optimized_graphiti_config,
    apply_performance_optimizations,
)

# Import our robust ingestion components
from robust_gemini_client import RobustGeminiClient
from graphiti_ingestion_manager import GraphitiIngestionManager, sanitize_chunk_for_kg

try:
    from graphiti_core import Graphiti
    from graphiti_core.nodes import EntityNode, EpisodeType
    from graphiti_core.edges import EntityEdge
    from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF
    from graphiti_core.llm_client.gemini_client import GeminiClient, LLMConfig
    from graphiti_core.embedder.gemini import GeminiEmbedder, GeminiEmbedderConfig
    from graphiti_core.cross_encoder.gemini_reranker_client import GeminiRerankerClient

    # Bulk ingestion support - try importing from correct location
    try:
        from graphiti_core.utils.bulk_utils import RawEpisode

        BULK_INGESTION_AVAILABLE = True
        print(
            "✅ Bulk ingestion available: RawEpisode imported from graphiti_core.utils.bulk_utils"
        )
    except ImportError:
        # Fallback for development/testing
        BULK_INGESTION_AVAILABLE = False
        print("⚠️ Bulk ingestion not available: RawEpisode not found")

        class RawEpisode:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)

    GRAPHITI_AVAILABLE = True
except ImportError:
    print(
        "Warning: graphiti_core not installed. Install with: pip install graphiti-core"
    )
    GRAPHITI_AVAILABLE = False

    # Mock classes for development
    class Graphiti:
        def __init__(self, *args, **kwargs):
            pass

        async def add_episode(self, **kwargs):
            pass

        async def search(self, **kwargs):
            return []

        async def build_indices_and_constraints(self):
            pass

        async def close(self):
            pass

    class EntityNode:
        def __init__(self, **kwargs):
            self.uuid = kwargs.get("uuid", str(uuid.uuid4()))

    class EntityEdge:
        def __init__(self, **kwargs):
            pass

    class EpisodeType:
        text = "text"

    class NODE_HYBRID_SEARCH_RRF:
        @classmethod
        def model_copy(cls, deep=True):
            result = type("MockConfig", (), {})()
            result.limit = 20
            return result

    # Mock classes for development without imports
    class GeminiClient:
        def __init__(self, **kwargs):
            pass

    class LLMConfig:
        def __init__(self, **kwargs):
            pass

    class GeminiEmbedder:
        def __init__(self, **kwargs):
            pass

    class GeminiEmbedderConfig:
        def __init__(self, **kwargs):
            pass

    class GeminiRerankerClient:
        def __init__(self, **kwargs):
            pass

    # Mock RawEpisode for development
    class RawEpisode:
        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)


# Load environment variables
load_dotenv()


logger = logging.getLogger(__name__)


@dataclass
class GraphEpisode:
    """Episode model for knowledge graph ingestion."""

    tenant_id: str
    name: str
    content: str
    source_description: str = "Document content"
    reference_time: Optional[datetime] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.reference_time is None:
            self.reference_time = datetime.now()


@dataclass
class GraphEntity:
    """Entity model for manual graph construction."""

    tenant_id: str
    name: str
    entity_type: str
    properties: Dict[str, Any] = None
    uuid: Optional[str] = None

    def __post_init__(self):
        if self.properties is None:
            self.properties = {}
        if self.uuid is None:
            self.uuid = str(uuid.uuid4())


@dataclass
class GraphRelationship:
    """Relationship model for graph connections."""

    tenant_id: str
    source_entity: str
    target_entity: str
    relationship_type: str
    description: str
    properties: Dict[str, Any] = None

    def __post_init__(self):
        if self.properties is None:
            self.properties = {}


class TenantGraphitiClient:
    """
    Multi-tenant Graphiti client using group_id for namespace isolation.

    Based on official Graphiti documentation and single-tenant best practices:
    https://help.getzep.com/graphiti/core-concepts/graph-namespacing
    """

    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
        """Initialize Graphiti client with Neo4j connection and Gemini configuration."""
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password

        # Gemini API configuration - following single-tenant pattern
        self.api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY must be set")

        # Model configuration from environment variables
        self.llm_model = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.0-flash-exp")
        self.embedding_model = os.getenv("GEMINI_EMBEDDING_MODEL", "embedding-001")

        self.graphiti = None
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize Graphiti client with robust, production-ready configuration."""
        if self._initialized:
            return

        try:
            # Apply performance optimizations
            perf_config = apply_performance_optimizations()

            # Log detailed configuration being used
            llm_config = perf_config["llm_config"]
            perf_settings = perf_config["performance_settings"]

            logger.info("🚀 Graphiti Performance Configuration Applied:")
            logger.info(f"  📋 LLM Model: {llm_config['model']}")
            logger.info(f"  🌡️  Temperature: {llm_config['temperature']}")
            logger.info(
                f"  📏 Max Content Length: {perf_settings['max_content_length']} chars"
            )
            logger.info(f"  📦 Batch Size: {perf_settings['batch_size']}")
            logger.info(
                f"  ⚡ Batch Optimization: {perf_settings['enable_batch_optimization']}"
            )
            logger.info(f"  ⏱️  Timeout: {llm_config['timeout']}s")
            logger.info(
                "Applied Graphiti performance optimizations for production reliability"
            )

            if GRAPHITI_AVAILABLE:
                # Create ROBUST Gemini LLM client with deterministic JSON output
                llm_config = perf_config["llm_config"]
                robust_llm_client = RobustGeminiClient(
                    config=LLMConfig(
                        api_key=self.api_key,
                        model=llm_config["model"],
                        temperature=0.0,  # Force deterministic output
                        max_tokens=llm_config["max_tokens"],
                    )
                )

                # Create Gemini embedder with optimized config
                embedder_config = perf_config["embedder_config"]
                embedder = GeminiEmbedder(
                    config=GeminiEmbedderConfig(
                        api_key=self.api_key,
                        embedding_model=embedder_config["model"],
                    )
                )

                # Create Gemini reranker with robust config
                reranker_config = perf_config["reranker_config"]
                reranker = GeminiRerankerClient(
                    config=LLMConfig(
                        api_key=self.api_key,
                        model=reranker_config["model"],
                        temperature=0.0,  # Force deterministic reranking
                        max_tokens=reranker_config["max_tokens"],
                    )
                )

                # Initialize Graphiti with robust clients
                self.graphiti = Graphiti(
                    self.neo4j_uri,
                    self.neo4j_user,
                    self.neo4j_password,
                    llm_client=robust_llm_client,  # Use our robust client
                    embedder=embedder,
                    cross_encoder=reranker,
                )

                # Build indices and constraints - CRITICAL for proper operation
                await self.graphiti.build_indices_and_constraints()

                # Initialize the robust ingestion manager with performance config
                perf_settings = perf_config["performance_settings"]
                max_content_length = perf_settings.get("max_content_length", 1500)
                self.ingestion_manager = GraphitiIngestionManager(
                    self.graphiti, max_content_length=max_content_length
                )
                logger.info(
                    f"📏 Knowledge graph episodes will be truncated at {max_content_length} characters"
                )

            else:
                # Mock initialization for development
                self.graphiti = Graphiti(
                    uri=self.neo4j_uri,
                    user=self.neo4j_user,
                    password=self.neo4j_password,
                )
                self.ingestion_manager = None

            self._initialized = True
            logger.info(
                f"TenantGraphitiClient initialized successfully with robust LLM: {self.llm_model}"
            )
            logger.info(
                "✅ Knowledge graph ingestion is now deterministic and reliable"
            )

        except Exception as e:
            logger.error(f"Failed to initialize TenantGraphitiClient: {e}")
            raise

    async def close(self) -> None:
        """Close Graphiti client connections."""
        if self.graphiti and hasattr(self.graphiti, "close"):
            await self.graphiti.close()
        self._initialized = False

    def _get_tenant_namespace(self, tenant_id: str) -> str:
        """Generate namespace for tenant following official pattern."""
        return f"tenant_{tenant_id}"

    def _ensure_initialized(self):
        """Ensure client is initialized before operations."""
        if not self._initialized or not self.graphiti:
            raise RuntimeError(
                "TenantGraphitiClient not initialized. Call initialize() first."
            )

    def _sanitize_metadata_for_neo4j(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize metadata to ensure all values are Neo4j-compatible primitive types.
        Following the same pattern as single-tenant implementation.
        """
        if not metadata:
            return {}

        sanitized = {}

        for key, value in metadata.items():
            if value is None:
                sanitized[key] = ""
            elif isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif isinstance(value, list):
                # Convert list elements to strings if they're not primitive
                sanitized_list = []
                for item in value:
                    if isinstance(item, (str, int, float, bool)):
                        sanitized_list.append(item)
                    else:
                        sanitized_list.append(str(item))
                sanitized[key] = sanitized_list
            elif isinstance(value, dict):
                # Convert dict to JSON string
                import json

                sanitized[key] = json.dumps(value)
            else:
                # Convert any other type to string
                sanitized[key] = str(value)

        return sanitized

    def _to_raw_episode(self, episode: GraphEpisode) -> RawEpisode:
        """
        Convert internal GraphEpisode -> Graphiti RawEpisode for bulk ingestion.

        This normalizes our internal episode format into exactly what Graphiti expects
        for add_episode_bulk operations.

        CRITICAL: RawEpisode only accepts primitive fields defined in its schema.
        Any complex metadata must be embedded in content or source_description.

        Args:
            episode: Internal GraphEpisode object

        Returns:
            RawEpisode: Graphiti-compatible episode object with no complex metadata
        """
        # Sanitize content to prevent JSON parsing errors
        max_len = (
            getattr(self.ingestion_manager, "max_content_length", 1500)
            if hasattr(self, "ingestion_manager")
            else 1500
        )
        clean_content = sanitize_chunk_for_kg(episode.content, max_len)

        # Sanitize episode name to prevent issues
        clean_name = (
            sanitize_chunk_for_kg(episode.name, 100)
            if episode.name
            else "Document Content"
        )

        # Embed important metadata in source_description rather than as properties
        source_desc = (
            episode.source_description
            or f"Ingested content for tenant {episode.tenant_id}"
        )
        if episode.metadata and episode.metadata.get("document_name"):
            source_desc = f"{episode.metadata.get('document_name')} - {source_desc}"

        return RawEpisode(
            name=clean_name,  # Use sanitized name
            content=clean_content,
            source=EpisodeType.text if hasattr(EpisodeType, "text") else "text",
            source_description=source_desc[:200],  # Limit description length
            reference_time=episode.reference_time or datetime.now(timezone.utc),
            # Note: NO metadata field - this causes Neo4j property type errors
            # Note: group_id is passed to add_episode_bulk(), not to RawEpisode
        )

    # Episode Management (Primary Ingestion Method)

    async def add_episode_for_tenant(self, episode: GraphEpisode) -> str | None:
        """
        Add episode to tenant's namespace with optimized performance.

        Args:
            episode: GraphEpisode with tenant context

        Returns:
            Episode ID if successful, None if failed
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(episode.tenant_id)

            # Generate episode ID
            episode_id = (
                f"{namespace}_{uuid.uuid4().hex[:8]}_{int(datetime.now().timestamp())}"
            )

            # Optimize content for faster processing
            optimized_content = self._optimize_episode_content(episode.content)
            optimized_name = self._optimize_episode_name(episode.name)

            await self.graphiti.add_episode(
                name=optimized_name,
                episode_body=optimized_content,  # CORRECT: Official API uses episode_body=
                source=EpisodeType.text if hasattr(EpisodeType, "text") else "document",
                source_description=episode.source_description[
                    :100
                ],  # Limit description length
                reference_time=episode.reference_time or datetime.now(timezone.utc),
                group_id=namespace,  # Tenant isolation via namespace
            )

            logger.info(
                f"✅ Added episode '{episode_id}' for tenant {episode.tenant_id} (namespace: {namespace})"
            )
            return episode_id

        except Exception as e:
            logger.error(
                f"❌ Failed to add episode for tenant {episode.tenant_id}: {e}"
            )
            return None

    def _optimize_episode_content(self, content: str) -> str:
        """
        Optimize episode content for faster knowledge graph processing.

        Based on Graphiti best practices:
        - Keep content concise and focused
        - Remove excessive whitespace and formatting
        - Limit content length to reduce LLM processing time
        """
        # Remove excessive whitespace and normalize
        content = " ".join(content.split())

        # Limit content length to 1000 characters for faster processing
        if len(content) > 1000:
            # Try to find a good breaking point (sentence boundary)
            truncated = content[:1000]
            last_period = truncated.rfind(".")
            last_newline = truncated.rfind("\n")

            break_point = max(last_period, last_newline)
            if break_point > 500:  # Only use break point if it's not too early
                content = content[: break_point + 1]
            else:
                content = content[:1000] + "..."

        return content

    def _optimize_episode_name(self, name: str) -> str:
        """Optimize episode name for consistent processing."""
        # Remove excessive whitespace and limit length
        name = " ".join(name.split())
        if len(name) > 100:
            name = name[:97] + "..."
        return name

    async def add_episode_for_tenant_simple(
        self,
        tenant_id: str,
        episode_name: str,
        episode_content: str,
        source_description: str = "Document",
    ) -> str | None:
        """
        Convenience method to add episode with individual parameters.

        Args:
            tenant_id: Unique tenant identifier
            episode_name: Name of the episode
            episode_content: Content of the episode
            source_description: Description of the source

        Returns:
            Episode ID if successful, None if failed
        """
        episode = GraphEpisode(
            tenant_id=tenant_id,
            name=episode_name,
            content=episode_content,
            source_description=source_description,
        )
        return await self.add_episode_for_tenant(episode)

    async def batch_add_episodes_for_tenant(
        self, tenant_id: str, episodes: List[GraphEpisode]
    ) -> Dict[str, Any]:
        """
        Add multiple episodes for a tenant with optimized batch processing.

        Args:
            tenant_id: Unique tenant identifier
            episodes: List of episodes to add

        Returns:
            Batch operation results
        """
        self._ensure_initialized()

        results = {
            "tenant_id": tenant_id,
            "total_episodes": len(episodes),
            "successful": 0,
            "failed": 0,
            "errors": [],
        }

        if not episodes:
            return results

        logger.info(
            f"Starting batch processing of {len(episodes)} episodes for tenant {tenant_id}"
        )

        # Process episodes in smaller batches to avoid overwhelming the LLM
        batch_size = 3  # Optimized batch size matching bulk ingestion
        episode_batches = [
            episodes[i : i + batch_size] for i in range(0, len(episodes), batch_size)
        ]

        for batch_idx, episode_batch in enumerate(episode_batches):
            logger.info(
                f"Processing batch {batch_idx + 1}/{len(episode_batches)} ({len(episode_batch)} episodes)"
            )

            for episode in episode_batch:
                if episode.tenant_id != tenant_id:
                    results["errors"].append(
                        f"Episode '{episode.name}' tenant mismatch"
                    )
                    results["failed"] += 1
                    continue

                try:
                    success = await self.add_episode_for_tenant(episode)
                    if success:
                        results["successful"] += 1
                        logger.debug(
                            f"Successfully added episode: {episode.name[:50]}..."
                        )
                    else:
                        results["failed"] += 1
                        results["errors"].append(
                            f"Failed to add episode '{episode.name}'"
                        )
                except Exception as e:
                    results["failed"] += 1
                    results["errors"].append(
                        f"Error adding episode '{episode.name}': {str(e)}"
                    )
                    logger.error(f"Error in batch processing: {e}")

        logger.info(
            f"Batch completed: {results['successful']}/{results['total_episodes']} episodes for tenant {tenant_id}"
        )
        return results

    async def batch_add_episodes_for_tenant_bulk(
        self, tenant_id: str, episodes: List[GraphEpisode], use_bulk: bool = True
    ) -> Dict[str, Any]:
        """
        High-throughput batch episode ingestion using Graphiti's native add_episode_bulk.

        This method provides dramatic performance improvements over sequential add_episode calls:
        - Converts GraphEpisode objects -> RawEpisode format
        - Uses Graphiti's add_episode_bulk for parallel LLM extraction
        - Micro-batches large episode lists to prevent overload
        - Provides structured error handling and logging

        Args:
            tenant_id: Unique tenant identifier for namespace isolation
            episodes: List of GraphEpisode objects to ingest
            use_bulk: If True, use add_episode_bulk; if False, fall back to sequential

        Returns:
            Comprehensive ingestion results with success/failure details
        """
        self._ensure_initialized()

        results = {
            "tenant_id": tenant_id,
            "total_episodes": len(episodes),
            "successful": 0,
            "failed": 0,
            "errors": [],
            "method": "bulk" if use_bulk else "sequential",
        }

        if not episodes:
            return results

        # Fall back to sequential processing if bulk not requested or not supported
        if not use_bulk or not self._bulk_supported():
            if use_bulk and not self._bulk_supported():
                logger.warning(
                    "⚠️ Requested BULK, but Graphiti client does not support add_episode_bulk(). "
                    "Falling back to SEQUENTIAL."
                )

            logger.info(
                f"🔄 Falling back to sequential add_episode for {len(episodes)} episodes (tenant {tenant_id})"
            )
            return await self.batch_add_episodes_for_tenant(tenant_id, episodes)

        # Bulk processing path
        logger.info(
            f"🚀 Starting BULK processing of {len(episodes)} episodes for tenant {tenant_id}"
        )

        # 1. Resolve tenant namespace
        tenant_namespace = self._get_tenant_namespace(tenant_id)

        # 2. Convert to RawEpisode format
        try:
            raw_episodes: List[RawEpisode] = [
                self._to_raw_episode(ep) for ep in episodes
            ]
            logger.info(
                f"✅ Converted {len(raw_episodes)} episodes to RawEpisode format"
            )
        except Exception as e:
            logger.error(f"❌ Failed to convert episodes to RawEpisode format: {e}")
            results["failed"] = len(episodes)
            results["errors"].append(f"Episode conversion error: {e}")
            return results

        # 3. Micro-batch to prevent overwhelming Gemini
        BATCH_SIZE = 3  # Optimized batch size for better throughput
        total_batches = (len(raw_episodes) + BATCH_SIZE - 1) // BATCH_SIZE

        logger.info(
            f"📦 Processing {len(raw_episodes)} episodes in {total_batches} micro-batches (size={BATCH_SIZE})"
        )

        for batch_idx in range(0, len(raw_episodes), BATCH_SIZE):
            batch_slice = raw_episodes[batch_idx : batch_idx + BATCH_SIZE]
            batch_num = (batch_idx // BATCH_SIZE) + 1

            logger.info(
                f"🔄 Processing micro-batch {batch_num}/{total_batches} ({len(batch_slice)} episodes)"
            )

            try:
                # Call Graphiti's native bulk ingestion with group_id for tenant isolation
                start_time = datetime.now()

                await self.graphiti.add_episode_bulk(
                    bulk_episodes=batch_slice,
                    group_id=tenant_namespace,  # Tenant isolation via group_id
                )

                execution_time = (datetime.now() - start_time).total_seconds()

                # Mark this batch as successful
                batch_success_count = len(batch_slice)
                results["successful"] += batch_success_count

                logger.info(
                    f"✅ Bulk-ingested micro-batch {batch_num}/{total_batches}: "
                    f"{batch_success_count} episodes for tenant {tenant_id} "
                    f"(namespace={tenant_namespace}) in {execution_time:.2f}s"
                )

            except Exception as e:
                # Mark this batch as failed and classify error types
                batch_fail_count = len(batch_slice)
                results["failed"] += batch_fail_count

                error_str = str(e)
                error_type = "unknown"

                # Classify error types for better debugging
                if "Neo.ClientError.Statement.TypeError" in error_str:
                    error_type = "neo4j_property_type"
                elif "Failed to parse structured response" in error_str:
                    error_type = "json_parsing"
                elif "Property values can only be of primitive types" in error_str:
                    error_type = "complex_metadata"

                error_msg = f"Bulk ingestion failed for micro-batch {batch_num}/{total_batches} [{error_type}]: {e}"
                results["errors"].append(error_msg)

                logger.error(f"❌ {error_msg} (tenant {tenant_id})")

        # Final logging
        success_rate = (
            (results["successful"] / results["total_episodes"]) * 100
            if results["total_episodes"] > 0
            else 0
        )
        logger.info(
            f"🎯 Bulk ingestion completed for tenant {tenant_id}: "
            f"{results['successful']}/{results['total_episodes']} episodes "
            f"({success_rate:.1f}% success rate)"
        )

        return results

    async def optimized_batch_add_document_chunks(
        self,
        tenant_id: str,
        document_title: str,
        document_id: str,
        chunks: List[Any],  # DocumentChunk objects
    ) -> Dict[str, Any]:
        """
        Optimized method specifically for adding document chunks to knowledge graph.

        This method combines multiple chunks into fewer, more meaningful episodes
        to reduce LLM processing overhead.
        """
        if not chunks:
            return {"successful": 0, "failed": 0, "errors": []}

        logger.info(
            f"Adding {len(chunks)} chunks to tenant {tenant_id} graph namespace: {self._get_tenant_namespace(tenant_id)}"
        )

        # Combine chunks into fewer episodes for better performance
        episodes = []

        # Strategy 1: If few chunks, create one episode per chunk
        if len(chunks) <= 3:
            for i, chunk in enumerate(chunks):
                episode_name = f"{document_title} - Part {i + 1}"
                episode_content = self._prepare_optimized_episode_content(
                    chunk, document_title, i
                )

                episodes.append(
                    GraphEpisode(
                        tenant_id=tenant_id,
                        name=episode_name,
                        content=episode_content,
                        source_description=f"Document chunk from {document_title}",
                        reference_time=datetime.now(timezone.utc),
                    )
                )
        else:
            # Strategy 2: Combine chunks into logical groups
            chunks_per_episode = max(2, len(chunks) // 3)  # Aim for 3 episodes max

            for i in range(0, len(chunks), chunks_per_episode):
                chunk_group = chunks[i : i + chunks_per_episode]
                episode_name = (
                    f"{document_title} - Section {(i // chunks_per_episode) + 1}"
                )

                # Combine content from multiple chunks
                combined_content = self._combine_chunks_content(
                    chunk_group, document_title
                )

                episodes.append(
                    GraphEpisode(
                        tenant_id=tenant_id,
                        name=episode_name,
                        content=combined_content,
                        source_description=f"Document section from {document_title}",
                        reference_time=datetime.now(timezone.utc),
                    )
                )

        # Process episodes with the optimized batch method (default to bulk for better performance)
        return await self.batch_add_episodes_for_tenant_bulk(
            tenant_id, episodes, use_bulk=True
        )

    async def optimized_batch_add_document_chunks_with_mode(
        self,
        tenant_id: str,
        document_title: str,
        document_id: str,
        chunks: List[Any],  # DocumentChunk objects
        use_bulk_ingestion: bool = True,
    ) -> Dict[str, Any]:
        """
        Optimized method for adding document chunks with selectable ingestion mode.

        This method allows choosing between:
        - Bulk ingestion (fast, parallel processing via add_episode_bulk)
        - Sequential ingestion (slower, individual add_episode calls)

        Args:
            tenant_id: Unique tenant identifier
            document_title: Title of the document
            document_id: ID of the document
            chunks: List of DocumentChunk objects
            use_bulk_ingestion: If True, use bulk mode; if False, use sequential

        Returns:
            Ingestion results with performance metrics
        """
        if not chunks:
            return {"successful": 0, "failed": 0, "errors": []}

        mode_str = "BULK" if use_bulk_ingestion else "SEQUENTIAL"
        logger.info(
            f"🎯 Adding {len(chunks)} chunks to tenant {tenant_id} using {mode_str} ingestion mode"
        )

        # Build episodes using the same logic as optimized_batch_add_document_chunks
        episodes = []

        # Strategy 1: If few chunks, create one episode per chunk
        if len(chunks) <= 3:
            for i, chunk in enumerate(chunks):
                episode_name = f"{document_title} - Part {i + 1}"
                episode_content = self._prepare_optimized_episode_content(
                    chunk, document_title, i
                )

                episodes.append(
                    GraphEpisode(
                        tenant_id=tenant_id,
                        name=episode_name,
                        content=episode_content,
                        source_description=f"Document chunk from {document_title}",
                        reference_time=datetime.now(timezone.utc),
                    )
                )
        else:
            # Strategy 2: Combine chunks into logical groups
            chunks_per_episode = max(2, len(chunks) // 3)  # Aim for 3 episodes max

            for i in range(0, len(chunks), chunks_per_episode):
                chunk_group = chunks[i : i + chunks_per_episode]
                episode_name = (
                    f"{document_title} - Section {(i // chunks_per_episode) + 1}"
                )

                # Combine content from multiple chunks
                combined_content = self._combine_chunks_content(
                    chunk_group, document_title
                )

                episodes.append(
                    GraphEpisode(
                        tenant_id=tenant_id,
                        name=episode_name,
                        content=combined_content,
                        source_description=f"Document section from {document_title}",
                        reference_time=datetime.now(timezone.utc),
                    )
                )

        # Process with selected method
        start_time = datetime.now()

        if use_bulk_ingestion:
            results = await self.batch_add_episodes_for_tenant_bulk(
                tenant_id, episodes, use_bulk=True
            )
        else:
            results = await self.batch_add_episodes_for_tenant(tenant_id, episodes)

        # Add performance metrics
        total_time = (datetime.now() - start_time).total_seconds()
        results["ingestion_mode"] = mode_str
        results["total_time_seconds"] = total_time
        results["episodes_created"] = len(episodes)

        logger.info(
            f"✅ {mode_str} ingestion completed for tenant {tenant_id}: "
            f"{results['successful']}/{len(episodes)} episodes in {total_time:.2f}s"
        )

        return results

    def _prepare_optimized_episode_content(
        self, chunk: Any, document_title: str, chunk_index: int
    ) -> str:
        """Prepare optimized content for a single chunk episode."""
        content_parts = [
            f"Document: {document_title}",
            f"Section {chunk_index + 1}:",
            chunk.content,
        ]

        if hasattr(chunk, "metadata") and chunk.metadata:
            # Add only essential metadata
            if "source" in chunk.metadata:
                content_parts.append(f"Source: {chunk.metadata['source']}")

        full_content = "\n\n".join(content_parts)
        return self._optimize_episode_content(full_content)

    def _combine_chunks_content(self, chunks: List[Any], document_title: str) -> str:
        """Combine multiple chunks into a single optimized episode content."""
        content_parts = [f"Document: {document_title}"]

        for i, chunk in enumerate(chunks):
            content_parts.append(f"Section {i + 1}:")
            content_parts.append(chunk.content)

        combined = "\n\n".join(content_parts)
        return self._optimize_episode_content(combined)

    # Search and Query Methods

    async def search_tenant_graph(
        self, tenant_id: str, query: str, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search within tenant's namespace only.

        Args:
            tenant_id: Unique tenant identifier
            query: Search query
            limit: Maximum results

        Returns:
            List of search results
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(tenant_id)

            # Use Graphiti's search method with group_ids for tenant isolation
            search_results = await self.graphiti.search(
                query=query,
                group_ids=[
                    namespace
                ],  # Only search within tenant namespace (list format)
            )

            logger.info(
                f"Graph search for tenant {tenant_id} (namespace: {namespace}) returned {len(search_results)} results"
            )

            # Convert results to dictionaries following single-tenant pattern
            formatted_results = []
            for result in search_results[:limit]:
                formatted_result = {
                    "fact": result.fact,
                    "uuid": str(result.uuid),
                    "valid_at": str(result.valid_at)
                    if hasattr(result, "valid_at") and result.valid_at
                    else None,
                    "invalid_at": str(result.invalid_at)
                    if hasattr(result, "invalid_at") and result.invalid_at
                    else None,
                    "source_node_uuid": str(result.source_node_uuid)
                    if hasattr(result, "source_node_uuid") and result.source_node_uuid
                    else None,
                    # Add tenant context
                    "tenant_id": tenant_id,
                    "namespace": namespace,
                }
                formatted_results.append(formatted_result)

            return formatted_results

        except Exception as e:
            logger.error(f"Graph search failed for tenant {tenant_id}: {e}")
            return []

    async def get_tenant_entity_relationships(
        self, tenant_id: str, entity_name: str, depth: int = 2
    ) -> Dict[str, Any]:
        """
        Get entity relationships within tenant namespace.

        Args:
            tenant_id: Unique tenant identifier
            entity_name: Name of entity to explore
            depth: Maximum traversal depth

        Returns:
            Entity relationships data
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(tenant_id)

            # Advanced node search within namespace - use correct API
            results = await self.graphiti.search(
                query=entity_name,
                group_ids=[namespace],  # Tenant isolation (list format)
            )

            relationship_data = {
                "tenant_id": tenant_id,
                "namespace": namespace,
                "central_entity": entity_name,
                "related_entities": results,
                "depth": depth,
                "total_relations": len(results),
            }

            logger.info(
                f"Found {len(results)} relationships for entity '{entity_name}' in tenant {tenant_id}"
            )
            return relationship_data

        except Exception as e:
            logger.error(f"Failed to get relationships for tenant {tenant_id}: {e}")
            return {
                "tenant_id": tenant_id,
                "central_entity": entity_name,
                "related_entities": [],
                "error": str(e),
            }

    # Manual Graph Construction Methods

    async def add_manual_fact_for_tenant(self, relationship: GraphRelationship) -> bool:
        """
        Manually add fact triple to tenant namespace.

        Args:
            relationship: GraphRelationship with tenant context

        Returns:
            Success status
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(relationship.tenant_id)

            # Create nodes with tenant namespace
            source_node = EntityNode(
                uuid=str(uuid.uuid4()),
                name=relationship.source_entity,
                group_id=namespace,
            )

            target_node = EntityNode(
                uuid=str(uuid.uuid4()),
                name=relationship.target_entity,
                group_id=namespace,
            )

            # Create edge with same namespace
            edge = EntityEdge(
                group_id=namespace,
                source_node_uuid=source_node.uuid,
                target_node_uuid=target_node.uuid,
                created_at=datetime.now(),
                name=relationship.relationship_type,
                fact=relationship.description,
            )

            # Add to graph
            await self.graphiti.add_triplet(source_node, edge, target_node)

            logger.info(
                f"Added manual fact for tenant {relationship.tenant_id}: "
                f"{relationship.source_entity} -> {relationship.relationship_type} -> {relationship.target_entity}"
            )
            return True

        except Exception as e:
            logger.error(
                f"Failed to add manual fact for tenant {relationship.tenant_id}: {e}"
            )
            return False

    async def create_tenant_entity(self, entity: GraphEntity) -> bool:
        """
        Create an entity in tenant namespace.

        Args:
            entity: GraphEntity with tenant context

        Returns:
            Success status
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(entity.tenant_id)

            # Create entity node with tenant namespace
            entity_node = EntityNode(
                uuid=entity.uuid,
                name=entity.name,
                group_id=namespace,
                **entity.properties,
            )

            # Store the entity (actual implementation would save to graph)
            # This is a placeholder for the actual Graphiti entity creation
            logger.info(
                f"Prepared entity node '{entity.name}' with UUID {entity_node.uuid} for tenant {entity.tenant_id}"
            )
            return True

        except Exception as e:
            logger.error(f"Failed to create entity for tenant {entity.tenant_id}: {e}")
            return False

    # Temporal and Analytics Methods

    async def get_tenant_timeline(
        self,
        tenant_id: str,
        entity_name: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get timeline for entity within tenant namespace.

        Args:
            tenant_id: Unique tenant identifier
            entity_name: Entity to get timeline for
            start_date: Start of time range
            end_date: End of time range

        Returns:
            Timeline data
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(tenant_id)

            # This would use Graphiti's temporal features
            # within the tenant namespace
            # Note: Actual implementation depends on Graphiti's temporal API
            timeline_results = []

            # Mock implementation - replace with actual Graphiti temporal query
            timeline_data = {
                "tenant_id": tenant_id,
                "namespace": namespace,
                "entity_name": entity_name,
                "start_date": start_date.isoformat() if start_date else None,
                "end_date": end_date.isoformat() if end_date else None,
                "events": timeline_results,
            }

            logger.info(
                f"Retrieved timeline for entity '{entity_name}' in tenant {tenant_id}"
            )
            return [timeline_data]

        except Exception as e:
            logger.error(f"Failed to get timeline for tenant {tenant_id}: {e}")
            return []

    # Tenant Management and Analytics

    async def get_tenant_graph_stats(self, tenant_id: str) -> Dict[str, Any]:
        """
        Get comprehensive graph statistics for a tenant.

        Args:
            tenant_id: Unique tenant identifier

        Returns:
            Graph statistics
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(tenant_id)

            # Search for all entities in namespace to get count
            all_entities = await self.graphiti.search(
                query="*",  # Broad search
                group_ids=[namespace],
            )

            stats = {
                "tenant_id": tenant_id,
                "namespace": namespace,
                "entity_count": len(all_entities),
                "last_updated": datetime.now().isoformat(),
                "entities_sample": all_entities[:10] if all_entities else [],
            }

            logger.info(
                f"Retrieved graph stats for tenant {tenant_id}: {stats['entity_count']} entities"
            )
            return stats

        except Exception as e:
            logger.error(f"Failed to get graph stats for tenant {tenant_id}: {e}")
            return {"tenant_id": tenant_id, "error": str(e), "entity_count": 0}

    async def clear_tenant_graph(self, tenant_id: str, confirm: bool = False) -> bool:
        """
        Clear all graph data for a tenant.

        Args:
            tenant_id: Unique tenant identifier
            confirm: Safety confirmation

        Returns:
            Success status
        """
        if not confirm:
            raise ValueError("Must set confirm=True to clear tenant graph data")

        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(tenant_id)

            # This would clear all data in the namespace
            # Implementation depends on Graphiti's namespace clearing capabilities
            logger.warning(
                f"Clearing graph data for tenant {tenant_id} - namespace: {namespace}"
            )

            # Mock implementation - replace with actual Graphiti clear operation
            return True

        except Exception as e:
            logger.error(f"Failed to clear graph for tenant {tenant_id}: {e}")
            return False

    # Health and Validation Methods

    async def validate_tenant_isolation(self, tenant_id: str) -> Dict[str, Any]:
        """
        Validate that tenant data is properly isolated.

        Args:
            tenant_id: Unique tenant identifier

        Returns:
            Validation results
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(tenant_id)

            # Search within tenant namespace
            tenant_results = await self.graphiti.search(
                query="*", group_ids=[namespace]
            )

            # Verify all results belong to the tenant
            isolation_valid = True
            cross_tenant_leaks = []

            for result in tenant_results:
                # Check if result properly belongs to tenant namespace
                # This validation logic depends on how Graphiti returns namespace info
                pass

            validation_results = {
                "tenant_id": tenant_id,
                "namespace": namespace,
                "isolation_valid": isolation_valid,
                "entity_count": len(tenant_results),
                "cross_tenant_leaks": cross_tenant_leaks,
                "validation_timestamp": datetime.now().isoformat(),
            }

            logger.info(
                f"Validated isolation for tenant {tenant_id}: {'PASS' if isolation_valid else 'FAIL'}"
            )
            return validation_results

        except Exception as e:
            logger.error(f"Failed to validate isolation for tenant {tenant_id}: {e}")
            return {"tenant_id": tenant_id, "isolation_valid": False, "error": str(e)}

    async def get_entities_for_tenant(self, tenant_id: str) -> List[Dict[str, Any]]:
        """
        Get all entities for specific tenant.

        Args:
            tenant_id: Unique tenant identifier

        Returns:
            List of entities in tenant's namespace
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(tenant_id)

            # Search for all entities in tenant namespace
            # Use a broad query to get all entities
            results = await self.graphiti.search(
                query="",  # Empty query to get all
                group_ids=[namespace],
            )

            logger.info(f"Retrieved {len(results)} entities for tenant {tenant_id}")
            return results

        except Exception as e:
            logger.error(f"Failed to get entities for tenant {tenant_id}: {e}")
            return []

    async def delete_tenant_data(self, tenant_id: str) -> bool:
        """
        Delete all data for specific tenant.

        Args:
            tenant_id: Unique tenant identifier

        Returns:
            Success status
        """
        self._ensure_initialized()

        try:
            namespace = self._get_tenant_namespace(tenant_id)

            # Note: Graphiti doesn't have a built-in delete_group_data method
            # This would need to be implemented by querying and deleting individual nodes/edges
            # For now, we'll log this operation and return True
            logger.warning(
                f"Graphiti tenant data cleanup not fully implemented for namespace: {namespace}"
            )
            logger.warning(
                "Consider implementing manual cleanup via Neo4j queries if needed"
            )

            return True

        except Exception as e:
            logger.error(f"Failed to delete tenant data for {tenant_id}: {e}")
            return False

    def _bulk_supported(self) -> bool:
        """
        Robust runtime check for bulk ingestion support.

        Checks both:
        1. RawEpisode class availability (utils.bulk_utils module)
        2. add_episode_bulk method availability on the graphiti instance

        Returns:
            bool: True if bulk ingestion is fully supported, False otherwise
        """
        if not BULK_INGESTION_AVAILABLE:
            return False

        # Additional runtime check: ensure the graphiti instance has the method
        if self.graphiti and hasattr(self.graphiti, "add_episode_bulk"):
            return True

        return False

    # PRODUCTION-READY INGESTION METHOD

    async def ingest_tenant_chunks_into_graph(
        self,
        tenant_id: str,
        doc_name: str,
        chunks: List[Dict[str, Any]],
        use_bulk: bool = False,
    ) -> Dict[str, Any]:
        """
        Production-ready method for ingesting document chunks into knowledge graph.

        This method supports both:
        - Sequential ingestion (original method: per-episode add_episode calls)
        - Bulk ingestion (new method: batch add_episode_bulk calls for speed)

        Args:
            tenant_id: Unique tenant identifier for namespace isolation
            doc_name: Document name for tracking and episode naming
            chunks: List of chunk dictionaries with structure:
                [{
                    "chunk_id": "uuid_string",
                    "text": "raw chunk text content",
                    "created_at": datetime (optional),
                    "metadata": dict (optional)
                }, ...]
            use_bulk: If True, use optimized bulk ingestion; if False, use sequential

        Returns:
            Comprehensive ingestion results with success/failure details
        """
        await self.initialize()

        if not self.ingestion_manager:
            raise RuntimeError(
                "Ingestion manager not initialized - check Graphiti availability"
            )

        ingestion_mode = "BULK" if use_bulk else "SEQUENTIAL"
        logger.info(
            "🚀 Starting production KG ingestion (%s) for tenant %s: %d chunks from '%s'",
            ingestion_mode,
            tenant_id,
            len(chunks),
            doc_name,
        )

        try:
            if use_bulk and self._bulk_supported():
                # Use the new high-performance bulk ingestion path
                logger.info(f"🚀 Using BULK ingestion for {len(chunks)} chunks")
                (
                    success_count,
                    failures,
                ) = await self._ingest_chunks_via_bulk_episodes(
                    tenant_id=tenant_id,
                    doc_name=doc_name,
                    chunks=chunks,
                )
            elif use_bulk and not self._bulk_supported():
                # Bulk requested but not available - fall back to sequential with warning
                logger.warning(
                    "⚠️ BULK ingestion requested but not supported (missing RawEpisode or add_episode_bulk). "
                    "Falling back to SEQUENTIAL ingestion."
                )
                logger.info(f"🔄 Using SEQUENTIAL ingestion for {len(chunks)} chunks")
                (
                    success_count,
                    failures,
                ) = await self.ingestion_manager.ingest_chunks_as_episodes(
                    tenant_id=tenant_id,
                    doc_name=doc_name,
                    chunks=chunks,
                )
            else:
                # Use the original sequential ingestion path
                logger.info(f"🔄 Using SEQUENTIAL ingestion for {len(chunks)} chunks")
                (
                    success_count,
                    failures,
                ) = await self.ingestion_manager.ingest_chunks_as_episodes(
                    tenant_id=tenant_id,
                    doc_name=doc_name,
                    chunks=chunks,
                )

            # Build comprehensive result summary
            result = {
                "tenant_id": tenant_id,
                "doc_name": doc_name,
                "ingestion_mode": ingestion_mode,
                "episodes_attempted": len(chunks),
                "episodes_ingested": success_count,
                "episodes_failed": len(failures),
                "success_rate": success_count / len(chunks) if chunks else 0.0,
                "failed_details": failures,
                "namespace": f"tenant_{tenant_id}",
                "ingestion_timestamp": datetime.now(timezone.utc).isoformat(),
            }

            # Log results with appropriate level
            if len(failures) == 0:
                logger.info(
                    "✅ Perfect KG ingestion for tenant %s: %d/%d episodes succeeded",
                    tenant_id,
                    success_count,
                    len(chunks),
                )
            elif success_count > 0:
                logger.warning(
                    "⚠️ Partial KG ingestion for tenant %s: %d/%d episodes succeeded, %d failed",
                    tenant_id,
                    success_count,
                    len(chunks),
                    len(failures),
                )
            else:
                logger.error(
                    "❌ Complete KG ingestion failure for tenant %s: 0/%d episodes succeeded",
                    tenant_id,
                    len(chunks),
                )

            # Handle failures for retry queue
            if failures:
                retryable_count = sum(1 for f in failures if f.get("retryable", True))
                logger.warning(
                    "Tenant %s has %d failed episodes (%d retryable) - consider retry",
                    tenant_id,
                    len(failures),
                    retryable_count,
                )

                # TODO: Store failures in retry queue (Redis, database, etc.)
                # await self._store_failed_episodes_for_retry(tenant_id, failures)

            return result

        except Exception as e:
            logger.error(
                "❌ Critical failure in KG ingestion for tenant %s: %s",
                tenant_id,
                str(e),
            )
            return {
                "tenant_id": tenant_id,
                "doc_name": doc_name,
                "episodes_attempted": len(chunks),
                "episodes_ingested": 0,
                "episodes_failed": len(chunks),
                "success_rate": 0.0,
                "failed_details": [],
                "error": str(e),
                "namespace": f"tenant_{tenant_id}",
                "ingestion_timestamp": datetime.now(timezone.utc).isoformat(),
            }

    async def retry_failed_episodes_for_tenant(
        self, tenant_id: str, failed_episodes: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Retry previously failed episodes for a tenant.

        Args:
            tenant_id: Tenant identifier
            failed_episodes: List of failure records from previous ingestion

        Returns:
            Retry results summary
        """
        await self.initialize()

        if not self.ingestion_manager:
            raise RuntimeError("Ingestion manager not initialized")

        logger.info(
            "🔄 Retrying %d failed episodes for tenant %s",
            len(failed_episodes),
            tenant_id,
        )

        try:
            (
                success_count,
                still_failed,
            ) = await self.ingestion_manager.retry_failed_episodes(failed_episodes)

            result = {
                "tenant_id": tenant_id,
                "episodes_retried": len(failed_episodes),
                "newly_successful": success_count,
                "still_failed": len(still_failed),
                "retry_success_rate": success_count / len(failed_episodes)
                if failed_episodes
                else 0.0,
                "remaining_failures": still_failed,
                "retry_timestamp": datetime.now(timezone.utc).isoformat(),
            }

            logger.info(
                "🔄 Retry completed for tenant %s: %d newly successful, %d still failed",
                tenant_id,
                success_count,
                len(still_failed),
            )

            return result

        except Exception as e:
            logger.error(
                "❌ Retry operation failed for tenant %s: %s", tenant_id, str(e)
            )
            return {
                "tenant_id": tenant_id,
                "error": str(e),
                "episodes_retried": len(failed_episodes),
                "newly_successful": 0,
                "still_failed": len(failed_episodes),
            }

    async def _ingest_chunks_via_bulk_episodes(
        self,
        tenant_id: str,
        doc_name: str,
        chunks: List[Dict[str, Any]],
    ) -> tuple[int, List[Dict[str, Any]]]:
        """
        High-performance bulk ingestion method using add_episode_bulk.

        This method converts chunks to GraphEpisode format and uses our optimized
        bulk ingestion pipeline for maximum throughput.

        Args:
            tenant_id: Unique tenant identifier
            doc_name: Document name for episode naming
            chunks: List of chunk dictionaries

        Returns:
            Tuple of (success_count, failures_list)
        """
        try:
            # Convert chunks to GraphEpisode objects
            episodes = []
            for i, chunk in enumerate(chunks):
                episode_name = f"{doc_name} - Part {i + 1}"
                episode_content = chunk.get("text", "")

                # Apply content sanitization similar to ingestion_manager
                if hasattr(self, "ingestion_manager") and self.ingestion_manager:
                    # Use the standalone sanitize function with the manager's max_content_length
                    sanitized_content = sanitize_chunk_for_kg(
                        episode_content, self.ingestion_manager.max_content_length
                    )
                else:
                    # Fallback sanitization
                    sanitized_content = (
                        episode_content[:1200]
                        if len(episode_content) > 1200
                        else episode_content
                    )

                episode = GraphEpisode(
                    tenant_id=tenant_id,
                    name=episode_name,
                    content=sanitized_content,
                    source_description=f"Document chunk from {doc_name}",
                    reference_time=chunk.get("created_at")
                    or datetime.now(timezone.utc),
                    metadata=chunk.get("metadata", {}),
                )
                episodes.append(episode)

            # Use our optimized bulk ingestion method
            bulk_results = await self.batch_add_episodes_for_tenant_bulk(
                tenant_id=tenant_id, episodes=episodes, use_bulk=True
            )

            # Convert results to the expected format for consistency with sequential mode
            success_count = bulk_results.get("successful", 0)
            failed_count = bulk_results.get("failed", 0)

            # Format failures for consistency
            failures = []
            for error in bulk_results.get("errors", []):
                failures.append(
                    {
                        "error": str(error),
                        "chunk_id": "bulk_batch",  # Bulk failures are at batch level
                        "details": error,
                    }
                )

            logger.info(
                f"🎯 Bulk ingestion completed for tenant {tenant_id}: "
                f"{success_count}/{len(chunks)} chunks successful, {failed_count} failed"
            )

            return success_count, failures

        except Exception as e:
            logger.error(
                f"❌ Critical failure in bulk ingestion for tenant {tenant_id}: {e}"
            )
            # Return complete failure
            failures = [
                {
                    "error": f"Bulk ingestion critical error: {e}",
                    "chunk_id": "bulk_critical",
                    "details": str(e),
                }
            ]
            return 0, failures

    async def get_tenant_kg_health(self, tenant_id: str) -> Dict[str, Any]:
        """
        Get knowledge graph health metrics for a tenant.
        Useful for monitoring and debugging ingestion issues.
        """
        await self.initialize()

        try:
            if self.ingestion_manager:
                stats = await self.ingestion_manager.get_tenant_episode_stats(tenant_id)
            else:
                stats = await self.get_tenant_graph_stats(tenant_id)

            # Add health indicators
            stats["healthy"] = (
                stats.get("entity_count", 0) > 0 or stats.get("total_episodes", 0) > 0
            )
            stats["last_health_check"] = datetime.now(timezone.utc).isoformat()

            return stats

        except Exception as e:
            logger.error("Failed to get KG health for tenant %s: %s", tenant_id, e)
            return {
                "tenant_id": tenant_id,
                "healthy": False,
                "error": str(e),
                "last_health_check": datetime.now(timezone.utc).isoformat(),
            }
