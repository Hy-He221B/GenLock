"""Run the isolated defense commands from the repository root."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from genlock_defend.cli import main
if __name__ == "__main__":
    raise SystemExit(main())
