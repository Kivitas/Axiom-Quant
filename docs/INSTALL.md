# Install AXIOM on Windows, macOS and Linux

These steps install the dashboard and the research library. You need an internet connection and about 1 GB of free disk space (the installed app uses roughly 700 MB).
Nothing is compiled: every required dependency has a ready-made package for the systems below.

| System | Supported | Notes |
|---|---|---|
| Windows 10 or 11, 64-bit (Intel/AMD) | yes | on Windows on ARM, install the **64-bit (x86-64)** Python: `pyarrow` has no ARM package |
| macOS 12 Monterey or newer, Apple silicon | yes | |
| macOS 12 Monterey or newer, Intel | yes | the TimesFM and decision-engine extras are not available (no PyTorch package) |
| Linux, x86-64 or ARM64, glibc 2.28 or newer | yes | Ubuntu 20.04, Debian 10, Fedora 29, RHEL 8 or newer; not Alpine (musl) |

Python 3.10 or newer is needed; **3.12 or 3.13 is recommended** (CI tests 3.10 to 3.13).
What has been tested on which system: [see below](#what-is-tested).

Jump to: [Windows](#windows) · [macOS](#macos-12-or-newer) · [Linux](#linux) · [Check](#check-the-installation) ·
[Update or remove](#update-or-remove) · [Optional parts](#optional-parts) · [Problems](#problems)

## Windows

1. Install **Python 3.13** from [python.org/downloads/windows](https://www.python.org/downloads/windows/): choose *Windows
   installer (64-bit)*. Keep the *py launcher* option ticked.
2. Install **Git** from [git-scm.com](https://git-scm.com/download/win) with the default options.
3. Open **PowerShell** (Start menu, type `powershell`) and run these one at a time:

```powershell
git clone --recurse-submodules https://github.com/Kivitas/Axiom-Quant.git
```
```powershell
cd Axiom-Quant
```
```powershell
py -3.13 -m venv .venv
```
```powershell
.venv\Scripts\python -m pip install -e ".[app]"
```
```powershell
.venv\Scripts\python -m axiom.app
```

4. Open <http://127.0.0.1:8765> in Edge, Chrome or Firefox. Press `Ctrl+C` in PowerShell to stop the app.

To start it again later, open PowerShell in the `Axiom-Quant` folder and run the last command. You do not need to "activate" the
environment, so PowerShell's script-execution policy does not matter.

`make` is not part of Windows. The `make` commands in the other documents are shortcuts; [OPERATIONS.md](OPERATIONS.md) and the
`Makefile` show what they run.

## macOS 12 or newer

1. Install **Python 3.13** from [python.org/downloads/macos](https://www.python.org/downloads/macos/): choose the *macOS 64-bit
   universal2 installer*. It runs on macOS 10.13 and newer, on Apple silicon and Intel. Homebrew also works, but on macOS 12 it
   offers only limited support and may build Python from source.
2. Open **Terminal** and install Apple's command-line tools, which include Git (skip this if `git --version` already works):

```bash
xcode-select --install
```

3. Run these one at a time:

```bash
git clone --recurse-submodules https://github.com/Kivitas/Axiom-Quant.git
```
```bash
cd Axiom-Quant
```
```bash
python3.13 -m venv .venv
```
```bash
.venv/bin/python -m pip install -e '.[app]'
```
```bash
.venv/bin/python -m axiom.app
```

4. Open <http://127.0.0.1:8765>. On macOS 12, use a current Chrome or Firefox, or Safari 16 or newer. Press `Ctrl+C` in Terminal
   to stop the app.

Do not use the `python3` that comes with Apple's tools: it is version 3.9, which is too old.

## Linux

1. Install Python, its `venv` module and Git.

   Ubuntu 22.04 or newer, Debian 12 or newer:

```bash
sudo apt update && sudo apt install -y python3 python3-venv git
```

   Fedora:

```bash
sudo dnf install -y python3 git
```

   Check the version with `python3 --version`. If it is older than 3.10 (for example on Ubuntu 20.04 or RHEL 8), install a newer
   Python first and use its name, such as `python3.12`, in step 2.

2. Run these one at a time:

```bash
git clone --recurse-submodules https://github.com/Kivitas/Axiom-Quant.git
```
```bash
cd Axiom-Quant
```
```bash
python3 -m venv .venv
```
```bash
.venv/bin/python -m pip install -e '.[app]'
```
```bash
.venv/bin/python -m axiom.app
```

3. Open <http://127.0.0.1:8765>. Press `Ctrl+C` in the terminal to stop the app.

## Check the installation

This starts the app on a free port, loads a small generated file, runs one analysis and stops. It should end with
`The installation works.`

macOS and Linux:

```bash
.venv/bin/python scripts/check_install.py
```

Windows:

```powershell
.venv\Scripts\python scripts\check_install.py
```

## Update or remove

To update, stop the app and run these in the `Axiom-Quant` folder, using `.venv\Scripts\python` on Windows:

```bash
git pull --recurse-submodules
```
```bash
.venv/bin/python -m pip install -e '.[app]'
```

To remove AXIOM, delete the `Axiom-Quant` folder. Saved research, reports and drawings are in a separate folder, `.axiom` in your
home directory (`%USERPROFILE%\.axiom` on Windows); delete it only if you no longer want them.

## Optional parts

Replace `.[app]` in the install command, for example `'.[app,geometry]'`.

| Extra | Adds | Windows | macOS Apple silicon | macOS Intel | Linux |
|---|---|---|---|---|---|
| `dev,verify,app,quantum` | everything needed to run the tests | yes | yes | yes | yes |
| `bayes`, `geometry` | JAX; optimal-transport and topology cross-checks | yes | yes | yes | yes |
| `forecast` | TimesFM forecasting (large; weights are for non-commercial use only) | yes | yes | **no** | yes |
| `decide` | the decision engines (large) | yes | yes | **no** | yes |

The Rust matching engine in `engine/` is separate and is not needed for the dashboard. Install Rust from
[rustup.rs](https://rustup.rs), then run `cargo test --release` in `engine/`.

## Problems

| What you see | What to do |
|---|---|
| Windows: `py` is not recognized | reinstall Python with the *py launcher* ticked, then open a new PowerShell window |
| Windows: `Python was not found; run without arguments to install from the Microsoft Store` | use `py -3.13` as above, not `python` |
| Windows: `Filename too long` during `git clone` | run `git config --global core.longpaths true` and clone again |
| macOS: `python3.13: command not found` | open a new Terminal window after installing Python |
| Linux: `ensurepip is not available` | install `python3-venv` (step 1), delete `.venv` and create it again |
| `requires a different Python` | the environment uses Python 3.9 or older: delete `.venv` and create it with a newer Python |
| `externally-managed-environment` | use the `.venv` commands exactly as written |
| pip starts compiling, or fails to build `pyarrow` | you have 32-bit or ARM Windows Python, or Alpine Linux: see the table at the top |
| Address already in use | add another port: `-m axiom.app --port 8800`, then open that port |

More: [OPERATIONS.md](OPERATIONS.md#troubleshooting).

## What is tested

CI runs the install commands of this page and `scripts/check_install.py`, then the non-browser test suite, on:

| System | Python |
|---|---|
| Ubuntu 26.04, x86-64 | 3.10, 3.11, 3.12, 3.13 |
| macOS 15, Apple silicon | 3.12 |
| macOS 15, Intel | 3.12 |
| Windows Server 2025, x86-64 | 3.12 |

Not run: **macOS 12, 13 and 14, desktop Windows 10 and 11, and other Linux distributions.** No hosted test machine exists for
macOS 12. For it, and for the others, it was checked on 2026-12-26 that every required dependency offers a ready-made package that
declares support for the system (Python 3.10 to 3.15, `app` extra). The page itself is tested in Chromium only.
