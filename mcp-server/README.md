# service-manual-reader MCP server

MCP server that exposes the service-manual extraction and reading tools to Claude Desktop.

See the repository [readme](../readme.md) for the tool list, configuration (environment
variables, model tiers) and test instructions, and [MCP-INTEGRATION.md](../MCP-INTEGRATION.md)
for tool parameters and return shapes.

Run locally:

```bash
uv sync
uv run main.py
```
