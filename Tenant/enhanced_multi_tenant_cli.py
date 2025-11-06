#!/usr/bin/env python3
"""
Enhanced Multi-Tenant CLI with Hierarchical Document Support
Supports both traditional and hierarchical document ingestion pipelines
"""

import asyncio
import argparse
import sys
import json
from pathlib import Path

# Import existing modules (these will need to be available)
try:
    from interactive_multi_tenant_cli import MultiTenantCLI, logger, setup_logging
except ImportError:
    # Fallback if original CLI not available
    print("Warning: interactive_multi_tenant_cli not found. Using basic setup.")
    import logging

    logger = logging.getLogger(__name__)

    def setup_logging():
        logging.basicConfig(level=logging.INFO)

    class MultiTenantCLI:
        def __init__(self):
            self.ingestion_service = None

        async def initialize(self):
            pass

        async def handle_document_ingestion(self, tenant_id, doc_path, options):
            print("Traditional ingestion not available without full CLI")
            return False


from hierarchical_ingestion import HierarchicalCLIHandler


class EnhancedMultiTenantCLI(MultiTenantCLI):
    """
    Enhanced CLI with hierarchical document ingestion capabilities
    """

    def __init__(self):
        super().__init__()
        self.hierarchical_handler = HierarchicalCLIHandler(self.ingestion_service)

    def setup_enhanced_parser(self):
        """Setup argument parser with hierarchical ingestion support"""
        parser = argparse.ArgumentParser(
            description="Enhanced Multi-Tenant RAG CLI with Hierarchical Document Support",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Traditional document ingestion
  python enhanced_cli.py ingest-doc tenant123 document.pdf --vector --graph
  
  # Hierarchical document ingestion
  python enhanced_cli.py ingest-hierarchical tenant123 ./processed_docs document.pdf --vector
  
  # Process and ingest in one command
  python enhanced_cli.py process-and-ingest tenant123 document.pdf ./output --vector --prefer docling
            """,
        )

        subparsers = parser.add_subparsers(dest="command", help="Available commands")

        # Traditional commands (from parent class)
        self._add_traditional_commands(subparsers)

        # New hierarchical commands
        self._add_hierarchical_commands(subparsers)

        return parser

    def _add_traditional_commands(self, subparsers):
        """Add traditional CLI commands"""
        # Create tenant
        create_tenant = subparsers.add_parser(
            "create-tenant", help="Create a new tenant"
        )
        create_tenant.add_argument("name", help="Tenant name")

        # List tenants
        subparsers.add_parser("list-tenants", help="List all tenants")

        # Traditional document ingestion
        ingest_doc = subparsers.add_parser("ingest-doc", help="Ingest a document")
        ingest_doc.add_argument("tenant_id", help="Tenant ID")
        ingest_doc.add_argument("document_path", help="Path to document")
        ingest_doc.add_argument(
            "--vector", action="store_true", help="Enable vector ingestion"
        )
        ingest_doc.add_argument(
            "--graph", action="store_true", help="Enable graph ingestion"
        )

        # Chat
        chat = subparsers.add_parser("chat", help="Interactive chat")
        chat.add_argument("tenant_id", help="Tenant ID")
        chat.add_argument("--query", help="Single query (non-interactive)")

    def _add_hierarchical_commands(self, subparsers):
        """Add hierarchical document processing commands"""

        # Hierarchical ingestion from pre-processed directory
        ingest_hier = subparsers.add_parser(
            "ingest-hierarchical", help="Ingest pre-processed hierarchical document"
        )
        ingest_hier.add_argument("tenant_id", help="Tenant ID")
        ingest_hier.add_argument(
            "processed_dir", help="Path to processed hierarchical directory"
        )
        ingest_hier.add_argument("document_name", help="Original document name")
        ingest_hier.add_argument(
            "--vector", action="store_true", help="Enable vector ingestion"
        )
        ingest_hier.add_argument(
            "--graph", action="store_true", help="Enable graph ingestion (future)"
        )

        # Process document hierarchically
        process_hier = subparsers.add_parser(
            "process-hierarchical", help="Process document into hierarchical structure"
        )
        process_hier.add_argument("document_path", help="Path to document")
        process_hier.add_argument("--out", help="Output directory", default=None)
        process_hier.add_argument(
            "--prefer",
            choices=["auto", "markitdown", "docling"],
            default="auto",
            help="Preferred conversion engine",
        )
        process_hier.add_argument(
            "--max-level", type=int, default=6, help="Maximum heading level"
        )
        process_hier.add_argument(
            "--max-title-len", type=int, default=60, help="Maximum title length"
        )
        process_hier.add_argument(
            "--clean", action="store_true", help="Clean output directory"
        )

        # Combined process and ingest
        process_ingest = subparsers.add_parser(
            "process-and-ingest",
            help="Process document hierarchically and ingest immediately",
        )
        process_ingest.add_argument("tenant_id", help="Tenant ID")
        process_ingest.add_argument("document_path", help="Path to document")
        process_ingest.add_argument("output_dir", help="Processing output directory")
        process_ingest.add_argument(
            "--vector", action="store_true", help="Enable vector ingestion"
        )
        process_ingest.add_argument(
            "--graph", action="store_true", help="Enable graph ingestion (future)"
        )
        process_ingest.add_argument(
            "--prefer",
            choices=["auto", "markitdown", "docling"],
            default="auto",
            help="Preferred conversion engine",
        )
        process_ingest.add_argument(
            "--max-level", type=int, default=6, help="Maximum heading level"
        )
        process_ingest.add_argument(
            "--clean", action="store_true", help="Clean output directory"
        )

        # Analyze hierarchical structure
        analyze = subparsers.add_parser(
            "analyze-structure", help="Analyze hierarchical document structure"
        )
        analyze.add_argument(
            "processed_dir", help="Path to processed hierarchical directory"
        )

    async def handle_command(self, args):
        """Enhanced command handler with hierarchical support"""
        try:
            if args.command == "create-tenant":
                return await self.handle_create_tenant(args.name)

            elif args.command == "list-tenants":
                return await self.handle_list_tenants()

            elif args.command == "ingest-doc":
                return await self.handle_traditional_ingestion(args)

            elif args.command == "chat":
                return await self.handle_chat(args)

            elif args.command == "ingest-hierarchical":
                return await self.handle_hierarchical_ingestion(args)

            elif args.command == "process-hierarchical":
                return await self.handle_process_hierarchical(args)

            elif args.command == "process-and-ingest":
                return await self.handle_process_and_ingest(args)

            elif args.command == "analyze-structure":
                return await self.handle_analyze_structure(args)

            else:
                print(f"Unknown command: {args.command}")
                return False

        except Exception as e:
            logger.error(f"Command failed: {str(e)}")
            print(f"❌ Error: {str(e)}")
            return False

    async def handle_hierarchical_ingestion(self, args):
        """Handle hierarchical document ingestion"""
        print(f"🔄 Starting hierarchical ingestion...")
        print(f"   Tenant: {args.tenant_id}")
        print(f"   Directory: {args.processed_dir}")
        print(f"   Document: {args.document_name}")

        # Validate inputs
        processed_dir = Path(args.processed_dir)
        if not processed_dir.exists():
            print(f"❌ Processed directory not found: {processed_dir}")
            return False

        manifest_path = processed_dir / "manifest.json"
        if not manifest_path.exists():
            print(f"❌ No manifest.json found. Run 'process-hierarchical' first.")
            return False

        # Setup ingestion options
        ingestion_options = {
            "vector_database": args.vector,
            "knowledge_graph": args.graph if hasattr(args, "graph") else False,
        }

        if not any(ingestion_options.values()):
            print(
                "❌ Please specify at least one ingestion method (--vector or --graph)"
            )
            return False

        try:
            # Perform hierarchical ingestion
            result = await self.hierarchical_handler.handle_hierarchical_ingestion(
                args.tenant_id,
                args.processed_dir,
                args.document_name,
                ingestion_options,
            )

            # Display results
            print(f"✅ Hierarchical ingestion completed!")
            print(f"   📊 Statistics:")
            print(f"      Total sections: {result['total_sections']}")
            print(f"      Processed sections: {result['processed_sections']}")
            print(f"      Total chunks: {result['total_chunks']}")
            print(f"      Successful embeddings: {result['successful_embeddings']}")

            if result["failed_sections"]:
                print(f"      ⚠️  Failed sections: {len(result['failed_sections'])}")
                for section in result["failed_sections"]:
                    print(f"         - Section {section}")

            return True

        except Exception as e:
            print(f"❌ Hierarchical ingestion failed: {str(e)}")
            return False

    async def handle_process_hierarchical(self, args):
        """Handle hierarchical document processing"""
        import subprocess

        print(f"🔄 Processing document hierarchically...")
        print(f"   Document: {args.document_path}")

        # Prepare command
        cmd = [sys.executable, "hierarchical_markdown_prep.py", args.document_path]

        if args.out:
            cmd.extend(["--out", args.out])

        cmd.extend(["--prefer", args.prefer])
        cmd.extend(["--max-level", str(args.max_level)])
        cmd.extend(["--max-title-len", str(args.max_title_len)])

        if args.clean:
            cmd.append("--clean")

        try:
            # Run hierarchical processing
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)

            print("✅ Hierarchical processing completed!")
            print(result.stdout)

            return True

        except subprocess.CalledProcessError as e:
            print(f"❌ Processing failed: {e.stderr}")
            return False
        except FileNotFoundError:
            print("❌ hierarchical_markdown_prep.py not found in current directory")
            return False

    async def handle_process_and_ingest(self, args):
        """Handle combined processing and ingestion"""
        print(f"🔄 Processing and ingesting document...")

        # Step 1: Process hierarchically
        process_args = argparse.Namespace(
            document_path=args.document_path,
            out=args.output_dir,
            prefer=args.prefer,
            max_level=args.max_level,
            max_title_len=60,
            clean=args.clean,
        )

        success = await self.handle_process_hierarchical(process_args)
        if not success:
            return False

        # Step 2: Ingest hierarchically
        document_name = Path(args.document_path).stem

        ingest_args = argparse.Namespace(
            tenant_id=args.tenant_id,
            processed_dir=args.output_dir,
            document_name=document_name,
            vector=args.vector,
            graph=args.graph if hasattr(args, "graph") else False,
        )

        return await self.handle_hierarchical_ingestion(ingest_args)

    async def handle_analyze_structure(self, args):
        """Analyze hierarchical document structure"""
        processed_dir = Path(args.processed_dir)
        manifest_path = processed_dir / "manifest.json"

        if not manifest_path.exists():
            print(f"❌ No manifest.json found in {processed_dir}")
            return False

        try:
            with open(manifest_path, "r") as f:
                manifest = json.load(f)

            print(f"📋 Document Structure Analysis")
            print(f"   Document root: {manifest.get('document_root', 'N/A')}")
            print(f"   Total sections: {len(manifest['sections'])}")

            # Analyze by level
            level_counts = {}
            for section in manifest["sections"]:
                level = section["level"]
                level_counts[level] = level_counts.get(level, 0) + 1

            print(f"\n   📊 Sections by level:")
            for level in sorted(level_counts.keys()):
                print(f"      Level {level}: {level_counts[level]} sections")

            # Show first few sections
            print(f"\n   📝 First 5 sections:")
            for i, section in enumerate(manifest["sections"][:5]):
                print(f"      {section['number']}. {section['title'][:60]}...")

            if len(manifest["sections"]) > 5:
                print(f"      ... and {len(manifest['sections']) - 5} more sections")

            return True

        except Exception as e:
            print(f"❌ Analysis failed: {str(e)}")
            return False

    # Keep existing methods from parent class
    async def handle_traditional_ingestion(self, args):
        """Handle traditional document ingestion (existing method)"""
        # Implementation from parent class
        return await super().handle_document_ingestion(
            args.tenant_id,
            args.document_path,
            {"vector_database": args.vector, "knowledge_graph": args.graph},
        )


async def main():
    """Enhanced CLI main function"""
    setup_logging()

    cli = EnhancedMultiTenantCLI()
    parser = cli.setup_enhanced_parser()

    if len(sys.argv) == 1:
        parser.print_help()
        return

    args = parser.parse_args()

    # Initialize CLI
    await cli.initialize()

    # Handle command
    success = await cli.handle_command(args)

    if success:
        print("\n✅ Command completed successfully")
    else:
        print("\n❌ Command failed")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
