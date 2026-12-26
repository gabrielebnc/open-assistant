# Display protocol

A display is a program that shows the panels of the assistant: the window for a Mac in
`src/openassistant/window/`, or another program or firmware for another device. It shares no code with the
assistant. It only uses this protocol: JSON over HTTP.

The assistant serves it at `http://127.0.0.1:8643` when `[display] mode` is `serve` or `window`. It only
accepts programs on the same computer. A display on another device needs a password or key first, which
does not exist yet.

## Reading

`GET /panels` returns every panel.

```json
{
  "version": 7,
  "panels": [
    {"name": "shopping", "title": "Shopping", "kind": "list", "data": {"items": []}}
  ]
}
```

`name` identifies the panel, `title` is for the user, and `kind` says what `data` looks like. A display
leaves out the kinds that it does not know. A panel that cannot be read is missing from the reply.

To see changes, ask again with the last `version`: `GET /panels?version=7`. The assistant then waits with
its reply. It answers at once when it starts or stops listening or after an action in a panel, and
otherwise after half a second, because other panels may have changed too. Send the next request after each
reply. A display that cannot wait leaves `version` out and asks, for example, twice a second.

| Kind | Data |
|---|---|
| `clock` | `now`: local time with offset, such as `2026-12-25T18:30:00+01:00` |
| `list` | `items`: objects with `id` (number), `text` and `done` (true when ticked), open items first |
| `timers` | `timers`: objects with `label` (may be empty), `seconds` (total) and `seconds_left` |
| `conversation` | `messages`: objects with `speaker` (`user` or `assistant`) and `text`, oldest first |
| `listening` | `listening`: true from the wake word until the command has ended; `wake_word`: how it is said, such as `Hey Jarvis` |

The `listening` panel is only there when the assistant listens to a microphone, so not in text mode.
Without a connection, show it as not listening.

Text is plain text. Do not interpret it as HTML.

## Acting

`POST /panels/<name>/<action>` with `Content-Type: application/json` does something in a panel. Only
panels of kind `list` have actions:

| Action | Body |
|---|---|
| `add` | `{"text": "milk"}` |
| `set_done` | `{"id": 3, "done": true}` |
| `remove_done` | `{"ids": [3, 4]}`: deletes these items for good, except those that are not ticked |

The reply is `200` with `{}`. An error is `400` (wrong body), `403`, `404` or `500`, with
`{"error": "..."}`.

## Refused requests

Requests with an `Origin` header, with a `Host` other than `127.0.0.1` or `localhost` and the port, or
posted with another content type get `403`. This keeps web pages in a browser from reading or changing
the panels.
