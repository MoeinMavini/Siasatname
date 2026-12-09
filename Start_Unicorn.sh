#!/bin/bash

source venv/bin/activate
cd Backend/
uvicorn api:app --reload --port 8000

