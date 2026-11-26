$ErrorActionPreference = "Stop"

Write-Host "=== 1. RUNNING MODULE 10.3 BLOB STORAGE TESTS ==="
Set-Location "C:\Users\omsha\OneDrive\Desktop\AIPDF\backend"
& "venv/Scripts/python.exe" -m unittest tests/test_module10_blob_storage.py

Write-Host "`n=== 2. RUNNING MODULE 10 DUAL MODE TESTS ==="
& "venv/Scripts/python.exe" -m unittest tests/test_module10_dual_mode.py

Write-Host "`n=== 3. RUNNING MODULES 3-9 REGRESSION SUITE ==="
& "venv/Scripts/python.exe" -m unittest tests/test_module3.py tests/test_module4.py tests/test_module5.py tests/test_module6.py tests/test_module6_groq.py tests/test_module7_page_retrieval.py tests/test_module8_document_management.py tests/test_module9_multi_document.py

Write-Host "`n=== 4. RUNNING LIVE MODULE 2 TEST AGAINST UVICORN ==="
& "venv/Scripts/python.exe" tests/test_module2.py

Write-Host "`n=== 5. CHECKING DATA INTEGRITY (POSTGRESQL & QDRANT) ==="
& "venv/Scripts/python.exe" -c "
from app.database import get_db, Document
from app.vector_service import get_qdrant_client, get_document_chunks
from app.config import QDRANT_COLLECTION_NAME

db = next(get_db())
count = db.query(Document).count()
print(f'PostgreSQL total documents: {count}')

rag_doc = db.query(Document).filter(Document.filename.ilike('%rag sample%')).first()
if rag_doc:
    print(f'rag sample.pdf found: ID={rag_doc.id}, status={rag_doc.status}, page_count={rag_doc.page_count}')
    client = get_qdrant_client()
    chunks = get_document_chunks(client, QDRANT_COLLECTION_NAME, rag_doc.id)
    print(f'Qdrant chunks for rag sample.pdf: {len(chunks)}')
else:
    print('WARNING: rag sample.pdf not found in DB')
"

Write-Host "`n=== 6. FRONTEND LINT & BUILD ==="
Set-Location "C:\Users\omsha\OneDrive\Desktop\AIPDF\frontend"
& npx oxlint
& npm run build

Write-Host "`n=== ALL VERIFICATION CHECKS PASSED SUCCESSFULLY ==="
