# PascalPanda panel

A small Tkinter window for the local llama.cpp proxy. It shows what is loaded,
swaps models, stops the server, and reports live speed and memory.

## Run

```bat
panel\run.cmd
```

Or from the repository root:

```bat
pythonw -m panel
```

Closing the window hides it to the tray. Quit from the tray menu to unload the
model and stop the proxy.

## Requirements

`python -m pip install -r panel\requirements.txt`

Tkinter ships with Python on Windows. `Pillow` and `psutil` are usually already
present. `pystray` is needed for the tray icon.

## What it talks to

The panel never starts `llama-server` directly. It talks to the proxy at
`127.0.0.1:8090` and starts or stops the proxy itself.

| Port | Bound to | Purpose |
|---|---|---|
| 8081 | 127.0.0.1 | llama-server |
| 8090 | 0.0.0.0 | proxy, OpenAI-compatible, key required from other devices |

## Other devices

Press **Copy key** for the endpoint URL and the bearer key.

```bash
curl http://<this-pc>:8090/v1/models -H "Authorization: Bearer <key>"
```

The key lives at `%USERPROFILE%\.config\llama-panel\llama.key` and is generated
on first proxy start. It is not stored in the repository.

Allow port 8090 on **Private** networks when Windows Firewall asks.

## Notes

- The proxy serves one model at a time. Loading a second model waits for any
  request in flight, then swaps.
- A load or unload can take a minute when the weights are cold.
- Speed readouts turn dim when no request is running. The dim value is the last
  measured rate, not a live one.
