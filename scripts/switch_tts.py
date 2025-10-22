#!/usr/bin/env python
"""
Utility script to switch the active TTS provider by updating the local .env file.

Usage:
    python scripts/switch_tts.py gtts
    python scripts/switch_tts.py elevenlabs --elevenlabs-voice EXAMPLE_ID
    python scripts/switch_tts.py coqui --coqui-model tts_models/en/vctk/vits
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict


ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
SUPPORTED_PROVIDERS = {"gtts", "elevenlabs", "coqui", "pyttsx3"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Switch the active TTS provider for the voice interviewer app.")
    parser.add_argument("provider", choices=sorted(SUPPORTED_PROVIDERS), help="TTS provider to activate")
    parser.add_argument("--elevenlabs-voice", help="Voice ID to use when ElevenLabs is selected")
    parser.add_argument("--coqui-model", help="Coqui model identifier to use when Coqui is selected")
    parser.add_argument("--coqui-voice", help="Coqui speaker/voice name to use when Coqui is selected")
    return parser.parse_args()


def load_env() -> Dict[str, str]:
    env_data: Dict[str, str] = {}
    if not ENV_PATH.exists():
        return env_data

    for line in ENV_PATH.read_text().splitlines():
        if not line or line.strip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env_data[key.strip()] = value.strip()
    return env_data


def write_env(env_data: Dict[str, str]) -> None:
    lines = [f"{key}={value}" for key, value in env_data.items()]
    ENV_PATH.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()

    env_data = load_env()
    env_data["TTS_PROVIDER"] = args.provider

    if args.provider == "elevenlabs":
        if args.elevenlabs_voice:
            env_data["ELEVENLABS_VOICE_ID"] = args.elevenlabs_voice
        if "ELEVENLABS_API_KEY" not in env_data:
            print("Warning: ELEVENLABS_API_KEY is not set in .env", file=sys.stderr)
    elif args.provider == "coqui":
        if args.coqui_model:
            env_data["COQUI_TTS_MODEL"] = args.coqui_model
        if args.coqui_voice is not None:
            env_data["COQUI_TTS_VOICE"] = args.coqui_voice
        try:
            import importlib

            importlib.import_module("TTS.api")
        except Exception:  # pragma: no cover - runtime check
            print(
                "Note: 'coqui' provider selected, but the 'TTS' package is not installed. "
                "Install it with `uv pip install TTS==0.22.0` (requires a C++ build toolchain).",
                file=sys.stderr,
            )

    write_env(env_data)

    print(f"TTS provider switched to '{args.provider}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
