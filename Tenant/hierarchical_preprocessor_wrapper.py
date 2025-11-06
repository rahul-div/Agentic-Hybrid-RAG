#!/usr/bin/env python3
"""
Wrapper class for hierarchical markdown preprocessing
Provides a class-based interface to the hierarchical_markdown_prep.py script
"""

import os
import sys
import subprocess
from pathlib import Path


class HierarchicalMarkdownPreprocessor:
    """Wrapper class for hierarchical markdown preprocessing."""

    def __init__(self):
        """Initialize the preprocessor."""
        # Find the hierarchical_markdown_prep.py script
        current_dir = Path(__file__).parent
        script_path = current_dir / "hierarchical_markdown_prep.py"

        if not script_path.exists():
            # Try parent directory
            script_path = current_dir.parent / "hierarchical_markdown_prep.py"

        if not script_path.exists():
            raise ImportError("hierarchical_markdown_prep.py not found")

        self.script_path = script_path

    def process_document(
        self,
        input_path: str,
        output_dir: str,
        prefer: str = "auto",
        max_level: int = 6,
        max_title_len: int = 60,
        clean: bool = True,
    ) -> bool:
        """
        Process a document hierarchically.

        Args:
            input_path: Path to input document
            output_dir: Output directory for processed files
            prefer: Preferred conversion engine ('auto', 'markitdown', 'docling')
            max_level: Maximum heading level to process
            max_title_len: Maximum title length for slugs
            clean: Whether to clean output directory

        Returns:
            True if processing succeeded, False otherwise
        """
        try:
            # Build command
            cmd = [sys.executable, str(self.script_path), input_path]
            cmd.extend(["--out", output_dir])
            cmd.extend(["--prefer", prefer])
            cmd.extend(["--max-level", str(max_level)])
            cmd.extend(["--max-title-len", str(max_title_len)])

            if clean:
                cmd.append("--clean")

            # Run the script
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)

            # Check if output files were created
            output_path = Path(output_dir)
            manifest_path = output_path / "manifest.json"

            return manifest_path.exists()

        except subprocess.CalledProcessError as e:
            print(f"Hierarchical processing failed: {e}")
            if e.stderr:
                print(f"Error output: {e.stderr}")
            return False
        except Exception as e:
            print(f"Hierarchical processing error: {e}")
            return False
