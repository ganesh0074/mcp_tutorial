# mcp_tutorial

## Gemini chat with MCP tools

Open two PowerShell terminals in the project folder.

### Terminal 1: start the MCP weather server

```powershell
.\.venv\Scripts\python.exe server.py
```

Leave this terminal running. The server listens at
`http://127.0.0.1:8000/mcp`.

### Terminal 2: start the Gemini chat

Set your Gemini API key, then run the chat client:

```powershell
$env:GOOGLE_API_KEY = "your-gemini-api-key"
.\.venv\Scripts\python.exe geminiaa.py
```

The chat client connects to the server and makes its weather tool available to
Gemini. Type `/exit` to quit. The summary is saved locally in
`chat_summary.txt`.

To use the browser flow viewer instead, start the client with `--ui`:

```powershell
.\.venv\Scripts\python.exe geminiaa.py --ui
```

It opens `http://127.0.0.1:8765` and shows model activity, MCP tool arguments
and results, and final replies. Gemini does not expose private chain-of-thought;
the viewer displays observable requests and responses instead.
