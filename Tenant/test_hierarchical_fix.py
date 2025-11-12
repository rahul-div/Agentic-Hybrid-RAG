#!/usr/bin/env python3
"""
Test script for hierarchical ingestion to verify duplicate key fix.
"""

import requests
import json

# API configuration
API_BASE_URL = "http://127.0.0.1:8000"
TENANT_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0ZW5hbnRfaWQiOiJhNWE5ZTEzNC0xNjc3LTQzMWItYWU3Yy04YjRjODIxOWZmYmQiLCJleHAiOjE3MzEyNjg0NDZ9.j7rGCIpVXSfVhWHqxJR88a69YaFKp9zq2T6hTT97HJw"


def test_hierarchical_ingestion():
    """Test hierarchical ingestion with a simple document."""

    # Test file path
    test_file_path = (
        "/Users/rahul/Desktop/Hybrid RAG/documents/Tenant 1/temporal_rag_test_story.md"
    )

    headers = {"Authorization": f"Bearer {TENANT_TOKEN}"}

    try:
        # Upload file for hierarchical processing
        with open(test_file_path, "rb") as f:
            files = {"file": (f.name, f, "text/markdown")}

            print("🚀 Testing hierarchical ingestion...")
            print(f"📁 File: {test_file_path}")

            response = requests.post(
                f"{API_BASE_URL}/documents/hierarchical",
                headers=headers,
                files=files,
                timeout=60,
            )

            print(f"📊 Response Status: {response.status_code}")

            if response.status_code == 200:
                result = response.json()
                print("✅ Hierarchical ingestion successful!")
                print(f"📝 Result: {json.dumps(result, indent=2)}")
            else:
                print("❌ Hierarchical ingestion failed!")
                print(f"🔥 Error: {response.text}")

    except FileNotFoundError:
        print(f"❌ Test file not found: {test_file_path}")
    except requests.exceptions.RequestException as e:
        print(f"❌ Request failed: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    test_hierarchical_ingestion()
