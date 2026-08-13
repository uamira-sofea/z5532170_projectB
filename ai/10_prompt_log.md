# Prompt log — Streamlit setup and dependency correction

## What I wanted

Diagnose why the Streamlit application failed to launch and correct the
environment or application issue without changing the project design.

## Prompt(s)

"Investigate the Streamlit launch error in the Part B project. Confirm the
correct application entry point, identify why the application fails during
execution, and apply the smallest reliable correction so the dashboard can run
locally from the project folder."

## What the assistant produced

The assistant first identified that the Streamlit command was being run from
the repository root while the application file was located inside the Part B
folder. After the correct entry point was used, the app failed because Altair
imported `jsonschema`, which then attempted to import `define` from an
incorrect or broken `attrs` installation. The assistant corrected the Python
environment by ensuring the required package versions were recorded in the
requirements files and installed through the project virtual environment.

## What was wrong or risky

The first risk was confusing a missing-file launch error with a code error. The
second risk was fixing the import problem through an ad hoc package install
that would work on my laptop but not for a marker or Streamlit deployment. A
Streamlit coursework app must be reproducible from the submitted requirements
files.

## What I changed and why

I kept the correction that made the app runnable from the Part B folder and
kept dependency changes in the requirements files rather than treating the
virtual environment as the source of truth. This made the local app, tests and
hand-in checker agree on the same environment.

