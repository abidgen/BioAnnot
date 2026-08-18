"""Local launcher UI for the biological annotation pipeline.

A single-user FastAPI app that runs on 127.0.0.1 and drives ``pipeline.py`` as a
subprocess, so lab members who do not use a terminal can configure and start a
run, watch its progress, and read or download the resulting HTML report.

Start it with ``./start_bioannot.sh`` (or the BioAnnot desktop entry).
"""
