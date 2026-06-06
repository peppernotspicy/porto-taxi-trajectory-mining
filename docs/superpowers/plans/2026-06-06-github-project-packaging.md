# GitHub Project Packaging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the Porto Taxi course assignment into a GitHub-ready portfolio project with runnable scripts, clear documentation, interview notes, and safe repository hygiene.

**Architecture:** Keep the existing four-task script structure intact. Add lightweight repository files around it: dependency list, ignore rules, compile smoke test, project README, and interview guide.

**Tech Stack:** Python, pandas, numpy, scipy, scikit-learn, matplotlib, folium, optional LightGBM, unittest/py_compile, Git/GitHub.

---

### Task 1: Compile Smoke Test

**Files:**
- Create: `tests/test_scripts_compile.py`

- [ ] Add a unittest that compiles `data_utils.py`, `task1_retrieval.py`, `task2_anomaly.py`, `task3_destination.py`, and `task4_duration.py` with `py_compile`.
- [ ] Run `python -m unittest tests.test_scripts_compile -v`.
- [ ] Confirm it fails on the existing `task1_retrieval.py` syntax error.

### Task 2: Fix Script Parse Error

**Files:**
- Modify: `task1_retrieval.py`

- [ ] Remove the stray `y` before the module docstring.
- [ ] Re-run `python -m unittest tests.test_scripts_compile -v`.
- [ ] Confirm all compile checks pass.

### Task 3: Repository Hygiene

**Files:**
- Create: `.gitignore`
- Create: `requirements.txt`

- [ ] Ignore raw data, Python cache files, macOS metadata, virtual environments, and local notebooks/checkpoints.
- [ ] List runtime dependencies required by the scripts, keeping `lightgbm` included because the recorded results used it.

### Task 4: GitHub README

**Files:**
- Modify: `README.md`

- [ ] Rewrite README as a portfolio project page.
- [ ] Include project overview, task table, architecture, dataset setup, commands, results, repository structure, and resume bullet.

### Task 5: Interview Guide

**Files:**
- Create: `docs/interview_guide.md`

- [ ] Add a concise Chinese interview narrative.
- [ ] Add likely interview Q&A covering methods, feature engineering, baselines, leakage prevention, metrics, limitations, and next improvements.

### Task 6: Git Preparation

**Files:**
- Local git metadata only.

- [ ] If the directory is not a git repository, run `git init`.
- [ ] Inspect `git status -sb`.
- [ ] Stage only intended project files.
- [ ] Commit with a clear message.
- [ ] Prepare GitHub publish command or create the remote repository if authentication is available.
