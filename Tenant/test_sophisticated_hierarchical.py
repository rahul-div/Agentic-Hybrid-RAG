#!/usr/bin/env python3
"""
Test script to verify sophisticated hierarchical chunking implementation
"""

import asyncio
import sys
import os

# Add the tenant directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from tenant_data_ingestion_service import TenantDataIngestionService


async def test_sophisticated_chunking():
    """Test the sophisticated hierarchical chunking methods."""

    # Mock tenant manager (minimal implementation for testing)
    class MockTenantManager:
        def __init__(self):
            self.graphiti_client = None

    # Create service
    service = TenantDataIngestionService(MockTenantManager())

    # Test data simulating hierarchical sections
    test_sections = [
        {
            "content": "# 1 Introduction\n\nThis is a long introduction section that should be chunked into multiple pieces because it contains a lot of detailed information about the project, its goals, scope, and methodology. "
            * 10,
            "metadata": {
                "section_id": "1",
                "title": "Introduction",
                "level": 1,
                "hierarchy_path": "Section 1: Introduction",
            },
        },
        {
            "content": "## 1.1 Project Goals\n\nThe main goals are efficiency and scalability. This section is shorter.",
            "metadata": {
                "section_id": "1.1",
                "title": "Project Goals",
                "level": 2,
                "hierarchy_path": "Section 1 > Section 1.1: Project Goals",
            },
        },
        {
            "content": "### 1.1.1 Technical Goals\n\nSpecific technical requirements and implementation details.",
            "metadata": {
                "section_id": "1.1.1",
                "title": "Technical Goals",
                "level": 3,
                "hierarchy_path": "Section 1 > Section 1.1 > Section 1.1.1: Technical Goals",
            },
        },
    ]

    print("🧪 Testing Sophisticated Hierarchical Chunking")
    print("=" * 60)

    for i, section in enumerate(test_sections):
        print(
            f"\n📄 Testing Section {section['metadata']['section_id']}: {section['metadata']['title']}"
        )
        print(f"📊 Level: {section['metadata']['level']}")
        print(f"📝 Content length: {len(section['content'])} characters")
        print(f"🔗 Hierarchy path: {section['metadata']['hierarchy_path']}")

        # Test chunk size calculation
        level = section["metadata"]["level"]
        optimal_size = service._get_optimal_chunk_size_by_level(level)
        print(f"🎯 Optimal chunk size for level {level}: {optimal_size} characters")

        # Test parent section extraction
        section_id = section["metadata"]["section_id"]
        parent_sections = service._extract_parent_sections_from_path(
            section["metadata"]["hierarchy_path"], section_id
        )
        print(f"👨‍👩‍👦 Parent sections: {parent_sections}")

        # Test context prefix building
        context_prefix = service._build_hierarchical_context_prefix(
            section_id,
            section["metadata"]["title"],
            parent_sections,
            section["metadata"]["hierarchy_path"],
        )
        print(f"🏷️ Context prefix: {context_prefix}")

        # Test sophisticated chunking
        try:
            chunks = await service._create_sophisticated_hierarchical_chunks(
                content=section["content"],
                section_level=level,
                section_id=section_id,
                section_title=section["metadata"]["title"],
                parent_sections=parent_sections,
                hierarchy_path=section["metadata"]["hierarchy_path"],
                document_id="test_doc_123",
                document_name="Test Document",
                original_metadata=section["metadata"],
            )

            print(f"✅ Created {len(chunks)} sophisticated chunks")

            for j, chunk in enumerate(chunks):
                chunk_content = chunk["content"]
                chunk_meta = chunk["metadata"]

                print(f"\n  📦 Chunk {j + 1}:")
                print(f"    📏 Content length: {len(chunk_content)} characters")
                print(
                    f"    🔗 Hierarchical context: {chunk_meta.get('hierarchical_context', 'N/A')}"
                )
                print(f"    📊 Chunk metadata keys: {list(chunk_meta.keys())}")
                print(f"    📝 Content preview: {chunk_content[:100]}...")

        except Exception as e:
            print(f"❌ Error creating chunks: {str(e)}")

    print("\n" + "=" * 60)
    print("✅ Sophisticated hierarchical chunking test completed!")


if __name__ == "__main__":
    asyncio.run(test_sophisticated_chunking())
