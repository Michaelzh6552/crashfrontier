# Install

Crash Frontier runs on Python 3.10 or later. Check the version in the environment
where you plan to run the examples.

```bash
python --version
```

Create a virtual environment to keep the package separate from the system interpreter.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate the environment in PowerShell with `.\.venv\Scripts\Activate.ps1`.

## pip

Install the package directly from GitHub.

```bash
python -m pip install "git+https://github.com/Michaelzh6552/crashfrontier.git"
```

The base installation includes the CSV reader and default solvers. For other file formats or additional solvers, choose the relevant extras.

| Extra | What it adds |
|---|---|
| `parquet` | Parquet readers (`pyarrow`) |
| `excel` | `openpyxl` for `.xlsx` and `.xlsm`. `.xls` needs `xlrd`; `.xlsb` needs `pyxlsb`. A missing engine raises `ImportError` for that suffix |
| `solvers` | ECOS and SCS, tried after CLARABEL on physical-measure cone programs |

```bash
python -m pip install "crashfrontier[parquet,excel,solvers] @ git+https://github.com/Michaelzh6552/crashfrontier.git"
```

Any subset works, for example `"crashfrontier[parquet] @ git+https://github.com/Michaelzh6552/crashfrontier.git"`.

## Check the install

```bash
python -c "import crashfrontier; print(crashfrontier.__version__)"
```

Once the command prints a version number, run the [first example](first-frontier.md)
or [load market data](data.md).

If the import raises `ModuleNotFoundError`, check which interpreter is active with `python -c "import sys; print(sys.executable)"`. Activate the intended environment and repeat the installation there.

## Install from a source tree

For an editable installation, run these commands from the directory containing `pyproject.toml`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

The same extras apply. `dev` adds `pytest` and is only useful when you run the test suite:

```bash
python -m pip install -e ".[parquet,excel,solvers,dev]"
```

Repeat the import check above. Then pass **your** data path to `Dataset.from_directory`; see [Market data](data.md).
