import sys
import time
import importlib

print("Python version:", sys.version)
print("Python executable:", sys.executable)

libraries = [
    "pymupdf",
    "requests",
    "pandas",
    "matplotlib.pyplot",
    "langchain_text_splitters"
]

for library in libraries:
    print(f"\nImporting {library}...", flush=True)
    start = time.perf_counter()
    importlib.import_module(library)
    elapsed = time.perf_counter() - start
    print(f"Success! Time taken: {elapsed:.2f} seconds")

print("\nEnvironment setup successful!")