#!/bin/bash

source venv/bin/activate
uvicorn main:app --reload --port 7860

