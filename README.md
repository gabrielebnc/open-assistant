# openassistant

A voice assistant that runs on your own computer. Say "Hey Jarvis", then your request. It tells the time and
the date, sets timers, keeps a shopping list and a to-do list, and passes other questions to a language model.
It only understands English.

## Install

You need macOS and Python 3.11 or newer.

```sh
git clone https://github.com/gabrielebnc/open-assistant.git
cd open-assistant
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[voice,window]'
openassistant setup
```

The last command downloads the speech models, about 500 MB.

## Use

```sh
openassistant run            # listen and answer by voice
openassistant run --display  # also open a window with the timers and lists
openassistant text           # type requests instead
openassistant doctor         # check the setup
```

macOS asks you to allow the microphone for the terminal.

## Language model

The time, timers and lists work without a language model. For other questions, use one of these:

- A server that speaks the OpenAI chat protocol, such as llama.cpp or Ollama. Set its address in `[llm]`. The
  default is the address that `scripts/run-llm.sh` uses, which starts a small model with llama.cpp. The model
  can search the web, and the search engines then see the query.
- Claude, through Claude Code and your subscription. Turn it on in `[claude]`. Your questions then go to
  Anthropic.

## Settings

Copy `config.example.toml` to `~/.config/openassistant/config.toml` and change what you need. It explains every
setting. Changes take effect after a restart.

## Licence

This project has no licence yet. The `voice` extra installs `piper-tts` (GPL-3.0-or-later), and `window`
installs PySide6 (LGPL).
