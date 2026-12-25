# Let an AI assistant use the paper desk

`mcp_server.py` connects an AI assistant, such as Claude, to the Swarm Desk on this computer.
The assistant can look at the desk and, with your approval, work its controls.
**All money is simulated. It cannot place a real order.**

It needs Python and nothing else. Nothing is connected until you follow the steps below.

## What the assistant can do

| Tool | What it does |
|---|---|
| `get_account` | Shows the account, limits and open positions |
| `get_prices` | Shows live prices and how old they are |
| `get_votes` | Shows each agent's vote and its reason |
| `get_activity` | Shows recent orders and the activity log |
| `get_candles` | Shows recent one-minute price bars |
| `pause_trading` | Pauses the swarm and keeps open positions |
| `start_trading` | Starts the swarm, which then trades by itself |
| `set_agent` | Switches one agent on or off |
| `place_simulated_order` | Buys or sells with simulated money |

The first five only read. The last four change your paper account, so set your assistant to ask
you before using them. Resetting the account, selling everything and clearing a loss-limit halt
are left out on purpose. Do those in the dashboard.

## Set it up

1. Start the desk and leave it running:

       python server.py

2. Find the full path of `mcp_server.py`. The examples use `C:\path\to\swarm-desk\mcp_server.py`;
   put your own path in its place.

3. Add it to your assistant.

   **Claude Code.** In a terminal, run:

       claude mcp add --transport stdio swarm-desk -- python "C:\path\to\swarm-desk\mcp_server.py"

   This adds it for the folder you are in. Check it with `claude mcp list`, and undo it with
   `claude mcp remove swarm-desk`.

   **Claude Desktop.** Open Settings, then Developer, then Edit Config. Add this to the file,
   keeping anything already there. Backslashes must be doubled:

       {
         "mcpServers": {
           "swarm-desk": {
             "command": "python",
             "args": ["C:\\path\\to\\swarm-desk\\mcp_server.py"]
           }
         }
       }

   Save it, quit Claude Desktop completely and open it again.

   **Another assistant.** Add a local "stdio" MCP server with the command `python` and the path
   above as its only argument.

4. Ask: "How is my paper account doing?"

If your desk uses another port, add `--port` and the number after the path. In Claude Desktop
these are two more items in `args`: `"--port", "8790"`.

## If something goes wrong

- **"The paper desk is not running"**: start it with `python server.py`, then ask again.
- **"The desk refused: ..."**: this is the desk's own reason, such as an order below the minimum.
- **"May or may not have gone through"**: the desk stopped answering partway. Look at the
  dashboard before repeating the order.
- **The assistant cannot start the server**: use the full path to Python instead of `python`.
  `where.exe python` shows it.

## Good to know

- It only connects to the desk at 127.0.0.1, which is this computer. What it reads is passed to
  your assistant, which may send it to the company that runs it.
- It allows at most 20 changes and 120 look-ups a minute. Pausing is never limited.
- It follows MCP version 2026-07-28 and also accepts the older 2025-11-25 and 2025-06-18.

## Tests

    python -m unittest test_mcp

These use a fake desk. To also test against a real one, which the test starts on port 8795 and
stops again, run this in PowerShell (it needs internet access):

    $env:MCP_E2E = "1"; python -m unittest test_mcp; $env:MCP_E2E = $null
