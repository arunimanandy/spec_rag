#!/bin/bash
cd "$(dirname "$0")"
source .venv/bin/activate
uvicorn ds_server:app --host 0.0.0.0 --port 7000
