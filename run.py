"""Execute the benchmark in a fresh local IPython process and save the outputs."""

from pathlib import Path
import base64
import os, shutil, argparse

import nbformat as nf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def execute(notebook, shell):
    counter = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        counter += 1
        cell.execution_count = counter
        cell.outputs = []
        print(f"[{counter:02d}] {cell.metadata['tags'][0]}", flush=True)
        with capture_output() as output:
            result = shell.run_cell(cell.source, store_history=True)
        result.raise_error()
        for name, text in [("stdout", output.stdout), ("stderr", output.stderr)]:
            if text:
                cell.outputs.append(nf.v4.new_output("stream", name=name, text=text))
        for item in output.outputs:
            data = {
                k: base64.b64encode(v).decode() if isinstance(v, bytes) else v
                for k, v in item.data.items()
            }
            cell.outputs.append(nf.v4.new_output("display_data", data=data, metadata=item.metadata))
    nf.validate(notebook)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the local benchmark in a fresh output folder."
    )
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="Run all 15 configurations on the first holdout and skip the two additional splits.",
    )
    parser.add_argument("--output", type=Path, default=Path("rerun"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    book = nf.read(root / "Egypt_Car_Price_Benchmark.ipynb", as_version=4)
    if args.primary_only:
        stop = next(
            i
            for i, c in enumerate(book.cells)
            if c.cell_type == "code" and "repeat" in c.metadata.get("tags", [])
        )
        book.cells = book.cells[: stop - 1] + [
            c for c in book.cells if "export" in c.metadata.get("tags", [])
        ]
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if folder == root:
        raise ValueError("Choose a different folder to preserve the reference run.")
    (folder / "data").mkdir(exist_ok=True)
    shutil.copyfile(root / "data/listings.csv", folder / "data/listings.csv")
    os.chdir(folder)
    execute(book, InteractiveShell.instance())
    nf.write(book, "Egypt_Car_Price_Rerun.ipynb")
    print(f"Completed in {folder}")
