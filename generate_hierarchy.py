#!/usr/bin/env python3
"""
Simple wrapper for generating hierarchical folder structures from PDFs
Usage: python generate_hierarchy.py <pdf_path> [output_folder]
"""

import sys
import subprocess
from pathlib import Path


def main():
    if len(sys.argv) < 2:
        print("Usage: python generate_hierarchy.py <pdf_path> [output_folder]")
        print("Example: python generate_hierarchy.py 'DIVAMI-BOLD.pdf' my_output")
        return

    pdf_path = sys.argv[1]
    output_folder = sys.argv[2] if len(sys.argv) > 2 else None

    if not Path(pdf_path).exists():
        print(f"Error: PDF file '{pdf_path}' not found")
        return

    # Build command
    cmd = ["python", "hierarchical_markdown_prep.py", pdf_path, "--clean"]
    if output_folder:
        cmd.extend(["--out", output_folder])

    print(f"🚀 Generating hierarchical structure from: {pdf_path}")
    print(f"📁 Command: {' '.join(cmd)}")
    print("-" * 50)

    # Run the command
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0:
        print(result.stdout)
        print("\n✅ Success!")
        print("\n📊 To view the folder structure, run:")
        output_dir = output_folder or f"{Path(pdf_path).stem}_hierarchy"
        print(f"   ls -la '{output_dir}'")
        print("\n📋 To see the table of contents:")
        print(f"   cat '{output_dir}/TOC.md'")
        print("\n📄 To see the fixed markdown:")
        print(f"   cat '{output_dir}/converted_fixed.md'")
    else:
        print("❌ Error occurred:")
        print(result.stderr)
        print(result.stdout)


if __name__ == "__main__":
    main()
