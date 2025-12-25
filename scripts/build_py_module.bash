#!/bin/bash

python3 -m venv ./venv/
source ./venv/bin/activate
pip install maturin
maturin develop
python3 test/pipeline.py
