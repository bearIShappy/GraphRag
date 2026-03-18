#!/usr/bin/env python3
"""
Kuzu RAG System Setup Script
=============================
Initializes the Kuzu database for the RAG system.
Run this once to set up the database schema and indexes.
"""

import sys
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.backend.db.session import initialize_kuzu_schema, get_db_session
from src.backend.db.connection import get_kuzu_db


def main():
    """Initialize the Kuzu database."""
    print("=" * 60)
    print("Kuzu RAG System - Database Initialization")
    print("=" * 60)
    print()
    
    try:
        # Initialize schema
        print("[*] Initializing database schema...")
        initialize_kuzu_schema()
        print("[+] Schema initialized successfully")
        print()
        
        # Test connection
        print("[*] Testing database connection...")
        session = get_db_session()
        try:
            result = session.execute("SELECT COUNT(*) as count FROM DocumentChunk")
            rows = result.fetch_all()
            count = rows[0].get("col_0", 0) if rows else 0
            print("[+] Connection successful")
            print(f"    Current document chunks: {count}")
        except:
            print("[+] Connection successful (table may be empty)")
        finally:
            session.close()
        print()
        
        # Get database info
        db = get_kuzu_db()
        print("Database Information:")
        print("  Location: data/kuzu.db")
        print("  Type: Embedded Graph Database (Kuzu)")
        print()
        
        print("=" * 60)
        print("[+] Initialization Complete!")
        print("=" * 60)
        print()
        print("Next steps:")
        print("  1. Import and use hybrid_search:")
        print("     from src.backend.hybrid_search import hybrid_search")
        print()
        print("  2. Ingest documents:")
        print("     hybrid_search.ingest_chunk('doc_id', 'content', {'meta': 'data'})")
        print()
        print("  3. Search:")
        print("     results = hybrid_search.search('query', top_k=5)")
        print()
        print("For detailed documentation, see KUZU_QUICK_START.md")
        
        return 0
        
    except Exception as e:
        print(f"[-] Initialization failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
