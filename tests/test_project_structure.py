from pathlib import Path

def test_required_project_files_exist():
    root = Path(__file__).resolve().parents[1]
    required = [
        root / "requirements.txt",
        root / ".env.example",
        root / "src" / "evidence_graphrag" / "settings.py",
        root / "src" / "evidence_graphrag" / "pipeline.py",
        root / "src" / "evidence_graphrag" / "app.py",
    ]
    assert all(path.exists() for path in required)
