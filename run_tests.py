"""Minimal test runner: discovers test_*() functions in tests/*.py and runs them.
Used only because this sandbox can't install pytest (no internet access). The
real repo should use pytest (see requirements.txt) -- this file is a dev
convenience, not a replacement, and can be deleted once pytest is available."""
import sys
import traceback
from pathlib import Path

TEST_DIR = Path(__file__).parent / "tests"
sys.path.insert(0, str(TEST_DIR))

passed, failed = 0, 0
for test_file in sorted(TEST_DIR.glob("test_*.py")):
    module_name = test_file.stem
    print(f"\n=== {module_name} ===")
    spec = __import__(module_name)
    for name in dir(spec):
        if name.startswith("test_"):
            fn = getattr(spec, name)
            try:
                fn()
                print(f"  PASS  {name}")
                passed += 1
            except Exception as e:
                print(f"  FAIL  {name}: {e}")
                traceback.print_exc(limit=2)
                failed += 1

print(f"\n{'='*50}\n{passed} passed, {failed} failed\n{'='*50}")
sys.exit(1 if failed else 0)
