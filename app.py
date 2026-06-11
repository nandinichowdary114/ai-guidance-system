"""
Standalone CodeTutor backend.

A tiny Flask server whose only job is to proxy lesson-generation requests to the
Gemma4 LLM gateway, keeping the API key off the browser. Completely independent
of the LMS backend.

Run:
    python app.py        # serves on http://localhost:5000
"""
import os

from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

from gemma_proxy import generate_lesson

load_dotenv()

app = Flask(__name__)
CORS(app)  # allow the Vite dev server (localhost:5173) to call this API


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/v1/code-tutor/generate")
def code_tutor_generate():
    body = request.get_json(silent=True) or {}
    payload, status = generate_lesson(body.get("topic", ""), body.get("language", ""))
    return jsonify(payload), status


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
