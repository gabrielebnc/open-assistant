# openassist

openassist is a voice assistant that runs on your own computer. It listens for a wake word,
answers by voice, and uses only open-source software. No paid model or LLM API is used, unless you
turn on Claude (see "Using Claude").

It answers simple requests, such as the time, the date and timers, without a language model. Fixed
phrases are matched directly, and a very small model recognizes other wordings. Other requests go to
a small local language model, which can call tools. The first tool is web search.
Tools are plugins, so a new tool, such as mail or a calendar, is added without changing the core.

## Install

You need macOS, Python 3.11 or newer, and Homebrew.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[voice,window,dev]'
brew install llama.cpp
```

The `voice` extra installs the speech libraries. Without it, text mode still works. The `window` extra
installs Qt (PySide6, about 350 MB, LGPL). It is only needed for the display window. After an update,
run the `pip install` command again.

## Start

Run these in order. Step 1 keeps running in its own terminal while the assistant is used.

1. Start the language model server. The first start downloads about 2.3 GB. Skip this step if you use
   Claude instead (see "Using Claude").

   ```sh
   scripts/run-llm.sh
   ```

2. Download the speech models, the voice (326 MB) and the light model (23 MB). This is needed once, and
   again after you choose another voice or engine.

   ```sh
   openassist setup
   ```

3. Check the setup. Each check prints `ok` or `FAIL` with a hint.

   ```sh
   openassist doctor
   ```

4. Start the assistant. Allow microphone access for the terminal when macOS asks.

   ```sh
   openassist run
   ```

   Say the wake word, then your request. Press Ctrl-C to stop.

`scripts/run-llm.sh` uses the model in the environment variable `OPENASSIST_MODEL`, which defaults to
`Qwen/Qwen3-4B-GGUF:Q4_K_M`. Any extra arguments are passed to `llama-server`.

## Text mode

Text mode sends typed requests through the same assistant, without microphone or speaker. It is the
quickest way to try a change.

```sh
openassist text
```

Type one request per line and read the reply. Press Ctrl-C or send end of file to stop. You can also
pipe requests in:

```sh
printf 'what time is it\nset a timer for 10 minutes\nhow long is left\n' | openassist text
```

This works with no language model running.

## Display

The display shows the panels of the assistant in a window. On this Mac, the window has six panels:
Time, Timers, Shopping, To-do, Conversation and Listening. The Conversation panel shows what was heard and
answered, which helps to see recognition mistakes.

The Listening panel lights up in green when the assistant has heard the wake word, and stays lit while it
listens to your request. It goes dark when you have finished, or after 4 seconds if you say nothing. Text
mode has no wake word, so this panel is not there.

To open the window with the assistant, add `--display`:

```sh
openassist run --display
openassist text --display
```

To have the window open every time, set this in the configuration file:

```toml
[display]
mode = "window"
```

With `mode = "serve"`, the assistant offers the panels to programs on this computer only. Then start
the window in another terminal:

```sh
openassist display
```

The window is a grid of 10 by 6 square cells, and every panel covers whole cells:

- Drag a panel by its title to move it. Drop it on another panel to swap the two. The Time and Listening
  panels have no title and can be dragged anywhere.
- Drag an edge or a corner to resize a panel. The panels next to it get smaller to make room.
- Point at a panel to see its close button. The menu "Panels", in the menu bar at the top of the screen,
  brings closed panels back.

The layout is saved, so it is the same after a restart. A new panel goes to a free space, or else takes half
of the largest panel. The colours follow the light or dark mode of the
Mac.

A display for another device can use the same protocol. The protocol is described in
`docs/display-protocol.md`. The assistant accepts only programs on this computer for now, so another
device needs a password or key first, which does not exist yet.

## What works without the language model

These requests are answered in a few milliseconds:

- The time and the date, for example "what time is it", "what time is it in Tokyo" or "what day is it
  today".
- Timers, for example "set a timer for 10 minutes for the pasta", "how long is left" and
  "cancel all timers".
- Lists, for example "add milk and eggs to the shopping list", "what's on my to-do list" and "tick milk
  off the shopping list". Items are never deleted by voice. "Remove milk from the shopping list" only
  ticks milk off. The button "Remove ticked items" in the display window deletes the ticked items.

Common wordings are matched by phrases. Other wordings, such as "got the time?" or "wake me up in half
an hour", are recognized by the light model, which runs inside openassist and needs about 100 MB of
memory. When it is not sure, the request goes to the language model. The `[light]` section of the
configuration turns it off or changes how sure it must be. `openassist --verbose text` shows what it
decides for each request.

Everything else, including web search, needs the language model server. If it is not running, the
assistant says that it cannot reach its language model. With Claude turned on, Claude gets these requests
instead, and the server is not needed (see "Using Claude").

## Configuration

The configuration file is `~/.config/openassist/config.toml`. If it does not exist, the defaults are
used. To use another file, pass `--config PATH` before the command, for example
`openassist --config my.toml run`.

`config.example.toml` lists every setting with its default. Copy it to the path above and change what
you need.

Changes take effect when the assistant is started again.

The wake word is set in `[speech]`:

- `hey_jarvis` (default)
- `hey_mycroft`
- `okay_nabu`
- `alexa`

`wake_cutoff` sets how sure the detector must be. Raise it if the assistant wakes by mistake.

## Voice

Two engines can speak, and both run on this computer. Choose one in `~/.config/openassist/config.toml`:

```toml
[speech]
tts_engine = "kokoro"
kokoro_voice = "af_heart"
kokoro_model = "full"
```

- `kokoro` (default) sounds more natural and pronounces more words well.
- `piper` answers sooner and needs less memory, which suits a small computer. Its voice is set with
  `piper_voice`.

Then run `openassist setup` and start the assistant again. To go back, change `tts_engine`. Each engine
keeps its own settings.

English voices of Kokoro include `af_heart`, `af_bella`, `am_michael` and `am_fenrir` (American), and
`bf_emma` and `bm_george` (British). The second letter means female or male. The
[list of voices](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) has grades for their
quality.

Measured on an Apple M4 Pro, with the first sound of an answer:

| Engine | Download | Memory | Short answer | Long first sentence (8 s of speech) |
|---|---|---|---|---|
| Kokoro, `full` | 326 MB | about 900 MB | 0.3 s | 1.0 s |
| Kokoro, `small` | 92 MB | about 500 MB | 0.15 s | 0.5 s |
| Piper | 64 MB | about 400 MB | 0.03 s | 0.1 s |

Kokoro was not tried on a Raspberry Pi. It is probably too slow there, so use Piper.

If a name or word is pronounced wrongly, write how it sounds. This works with both engines, and capitals
do not matter:

```toml
[speech.pronunciations]
"Goethe" = "Gurta"
"Kanye West" = "Kahn yay West"
```

Some trial is needed, because the engine reads the new spelling by its own rules. The display and the
terminal still show the original word.

## Using Claude

Claude can answer instead of the local language model, which is then not needed. It is off by default. It
uses [Claude Code](https://code.claude.com/docs) and your Claude subscription, so questions count against
the limits of your plan. An API key is never used, even when `ANTHROPIC_API_KEY` is set.

1. Install Claude Code and sign in. If you already use Claude Code on this computer, skip this step.

   ```sh
   claude auth login
   ```

2. Put this in `~/.config/openassist/config.toml`:

   ```toml
   [claude]
   enabled = true
   model = "haiku"
   effort = "low"
   ```

   `model` is `haiku`, `sonnet`, `opus` or the full name of a model. `effort` is `low`, `medium`, `high`,
   `xhigh` or `max`. For slow choices, also raise `request_timeout_seconds`, which is 20 by default.

3. Start the assistant again. `openassist doctor` now checks the sign-in instead of the language model
   server.

What works and what does not:

- The time, timers and lists work as before, without Claude, as long as the first two tiers recognize the
  wording.
- Claude answers everything else, from its own knowledge. It has no tools yet: it cannot search the web,
  set a timer or change a list, and it says so. It also cannot read files, run commands, or see your other
  Claude Code settings, connectors and plugins.
- If Claude fails, the assistant says why: no network, no answer in 20 seconds, the limit of the plan, or
  no sign-in. If `scripts/run-llm.sh` happens to be running, the local model answers instead, and the
  Conversation panel shows the reason. After the limit of the plan is reached, Claude is left alone for 15
  minutes.

Claude remembers the conversation until 3 minutes after its last answer. Say "new question" or "forget
that" to start over at once. Claude does not know what the first two tiers answered, so a follow-up to such
an answer must be a full question.

What leaves this computer: the requests that the first two tiers do not answer, with the date and time.
They go to Anthropic. The answers of the clock, timers and lists are not sent. Claude Code adds the email
address of your Claude account by itself. It saves no record of the conversation on this computer.

To go back to the local model, set `enabled = false`.

## How the parts fit together

```
microphone -> wake word -> recorder (VAD) -> speech to text
                                                 |
                                             Assistant           (central manager)
                                           |     |     |
                       tier 1: IntentRouter      |     tier 3: LLMAgent -> llama-server
                                           |     |          or ClaudeTier -> claude
                                           | tier 2: LightRouter
                                           |     |     |
                                            ToolRegistry
                                              |
                              plugins: clock, timers, lists, web_search, ...
                                                 |
speaker <- text to speech <- reply / timer announcement
```

- `contracts.py` holds the shared types. Modules depend on it, not on each other.
- `speech/kokoro.py` and `speech/piper.py` are the two engines for text to speech. Another engine is a
  class with the method `synthesize`, plus its name in `config.py` and in `_synthesizer` in `cli.py`.
- `Assistant` asks each tier in turn. A tier returns nothing when it cannot answer, and the next
  tier tries.
- `IntentRouter` matches phrases that a plugin supplies. `LightRouter` compares the meaning of the
  request with example requests that a plugin supplies. `LLMAgent` sends the request to the language
  model, which picks a tool.
- `ClaudeTier` takes the place of `LLMAgent` when Claude is enabled. It asks Claude through
  `ClaudeConnector` and calls no tools. It only asks `LLMAgent` when Claude fails.
- The other tiers call tools through one `ToolRegistry`, so each tool is written once.
- The first two tiers report their answers to `LLMAgent`, so that "and in London?" works after them.
- Plugins are found through the Python entry point group `openassist.plugins`.
- `DisplayServer` offers the panels of the plugins, the conversation and whether the assistant is
  listening on `127.0.0.1`, as JSON over HTTP. See `docs/display-protocol.md`.
- `window/` is the display for this Mac, made with Qt. It imports nothing else from openassist, so
  another display can replace it.

## Writing a plugin

A plugin provides tools, and optionally intents, which are phrases that call a tool without the
language model. The example below is a complete plugin that rolls a die. It has one tool, one intent
and an entry point.

Create the package `openassist_dice` with this file as `openassist_dice/plugin.py`:

```python
"""A plugin that rolls a die."""

import random
import re

from pydantic import BaseModel, Field

from openassist.contracts import Intent, Plugin, PluginContext, Tool


class RollArgs(BaseModel):
    sides: int = Field(default=6, ge=2, le=100, description="Number of sides on the die")


def roll(args: RollArgs) -> str:
    return f"You rolled a {random.randint(1, args.sides)}."


def create_plugin(context: PluginContext) -> Plugin:
    return Plugin(
        name="dice",
        tools=(Tool("roll_die", "Roll a die and report the result.", RollArgs, roll),),
        intents=(Intent("roll_die", re.compile(r"roll (?:a |the )?die"), lambda match: {}),),
    )
```

Then add the entry point to the `pyproject.toml` of that package:

```toml
[project.entry-points."openassist.plugins"]
dice = "openassist_dice.plugin:create_plugin"
```

Install it with `pip install -e .` in the package folder, then add `dice` to `enabled_plugins` in the
configuration file:

```toml
enabled_plugins = ["clock", "timers", "web_search", "dice"]
```

To let the light model recognize other wordings, write example requests and pass them to the plugin
with `Plugin(..., examples=(ROLL_EXAMPLES,))`:

```python
ROLL_EXAMPLES = Examples(
    "roll_die",
    ("roll a die", "throw the dice", "give me a random roll", "roll for me"),
    lambda utterance: {},
)
```

`Examples` is in `openassist.contracts`. Give 10 to 25 varied requests per tool. The function gets the
request in lower case without punctuation. It returns the arguments, or `None` to pass the request on
to the language model.

Rules for plugins:

- A tool handler returns a sentence that can be spoken. Raise `ToolError` with a sentence when the
  tool fails.
- The language model sees the tool name, its description and its arguments, so describe them
  clearly.
- An intent's pattern is matched against the whole request, after it is lowercased and punctuation
  is removed.
- A tool that waits on the network should set `slow=True`, so the assistant says that it is looking
  something up.
- A tool that returns information from elsewhere should set `evidence=True`. If the answer of the
  language model holds names or numbers that are not in the result, the assistant says so.
- Plugin settings come from `[plugin_settings.<name>]` in the configuration file.

A plugin can also show information in the display. It passes `panels=(Panel(...),)` to `Plugin`. The
panel's `kind` must be one that the display already knows: `clock`, `list`, `timers` or `conversation`.
Put the plugin's files in `context.data_dir`, a folder for the plugin's own data, which may not exist
yet. To keep capitals and commas in what the user said, pass `keep_text=True` to `Intent`, for example
`Intent(..., keep_text=True)`. Other intents get the text in lower case without punctuation.

## Using Ollama instead of llama-server

Any server that speaks the OpenAI chat protocol works. To use Ollama, start it and pull a model that
supports tools, for example `ollama pull qwen3:4b`. Then set these values in the configuration file:

```toml
[llm]
base_url = "http://127.0.0.1:11434/v1"
model = "qwen3:4b"
```

## Using a self-hosted SearXNG

By default, web search uses the `ddgs` library. To search through your own SearXNG instance first,
set its address:

```toml
[plugin_settings.web_search]
searxng_url = "http://127.0.0.1:8080"
```

SearXNG must allow the JSON format. In its `settings.yml`, add `json` to `search.formats`:

```yaml
search:
  formats:
    - html
    - json
```

If the SearXNG request fails, the assistant falls back to `ddgs`.

## Limits

- Speech recognition, speech output and the local language model run on your computer. Claude does not.
- Web search sends your query to public search engines.
- Search can fail. The assistant then says that search is unavailable.
- Answers from web search can be wrong. The small language model only sees short extracts of the
  pages. The assistant says "I could not confirm this" when an answer holds names or numbers that are
  not in the extracts, but it cannot notice a wrong choice among those that are.
- Timers are lost when the program stops. The conversation shown in the display is kept in memory
  only.
- The lists are stored unencrypted in `lists.db` in the data folder, `~/.local/share/openassist` by
  default.
- While a display is served, other user accounts on this computer could read the panels.
- The assistant cannot be interrupted while it is speaking. It does not listen while it speaks or
  thinks.
- Only English is supported.
- `piper-tts` is licensed under GPL-3.0-or-later. Kokoro (Apache-2.0) also uses the espeak-ng that is
  part of it. The project has no licence file yet, so the licence of the whole program is not decided.

## Development

```sh
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy && .venv/bin/pytest
```

Tests do not use the network, the microphone, the speaker or the models. Tests that do use the speech
models or the light model are marked `models` and run with `.venv/bin/pytest -m models`.
