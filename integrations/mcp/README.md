# EpochDB MCP Server — Packaging & Publishing Guide

EpochDB ships a native [Model Context Protocol (MCP)](https://modelcontextprotocol.io) server (`epochdb-mcp`) defined in [`epochdb/mcp_server.py`](../../epochdb/mcp_server.py).

## Quick Start (Zero-Install via `uvx`)

```bash
uvx --from "epochdb[mcp,embeddings,extraction]" epochdb-mcp
```

Or with a cloud embedding/extraction provider (lighter install, no local `torch`/`sentence-transformers` required):

```bash
OPENAI_API_KEY=sk-... EMBEDDING_MODEL=openai:text-embedding-3-small EMBEDDING_DIM=1536 EPOCHDB_EXTRACTION_MODEL=openai:gpt-4o-mini \
  uvx --from "epochdb[mcp]" epochdb-mcp
```

### Client Configuration (Claude Desktop / Cursor / VS Code / Antigravity)

Copy [`claude_desktop_config.json`](./claude_desktop_config.json) into your MCP client config:

```json
{
  "mcpServers": {
    "epochdb": {
      "command": "uvx",
      "args": ["--from", "epochdb[mcp,embeddings,extraction]", "epochdb-mcp"],
      "env": {
        "EPOCHDB_STORAGE_DIR": "/absolute/path/to/your/epochdb_data",
        "EMBEDDING_MODEL": "jersobh/epochdb-embed",
        "EMBEDDING_DIM": "384",
        "EPOCHDB_EXTRACTION_MODEL": "jersobh/epochdb-extractor"
      }
    }
  }
}
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `EPOCHDB_STORAGE_DIR` | `./.epochdb_data` | Directory for hot/cold tiers, WAL, and KG |
| `EMBEDDING_MODEL` | `jersobh/epochdb-embed` | Local SentenceTransformer or `openai:`, `google:`, `ollama:` prefix (legacy `EPOCHDB_MODEL` also supported as fallback) |
| `EMBEDDING_DIM` | `384` | Embedding vector dimension matching `EMBEDDING_MODEL` |
| `EPOCHDB_EXTRACTION_MODEL` | `jersobh/epochdb-extractor` | Triple extraction model (`jersobh/epochdb-extractor`, `local`, `google:`, `openai:`, `hf:`) |
| `EPOCHDB_TENANT` | *(none)* | Optional physical multi-tenant isolation key |
| `EPOCHDB_NAMESPACE` | *(none)* | Optional logical namespace scope |
| `OPENAI_API_KEY` | *(none)* | Required only when using `openai:` models |
| `GEMINI_API_KEY` | *(none)* | Required only when using `google:` models |

---

## Publishing to MCP Registries

The repository root contains the manifests required by the major MCP directories:

- [`server.json`](../../server.json) — Official MCP Registry manifest (`io.github.jersobh/epochdb`)
- [`smithery.yaml`](../../smithery.yaml) — Smithery configuration & `uvx` launch command
- [`glama.json`](../../glama.json) — Glama maintainer ownership verification
- `<!-- mcp-name: io.github.jersobh/epochdb -->` in [`README.md`](../../README.md) — PyPI package ownership proof

### 1. Official MCP Registry (`registry.modelcontextprotocol.io`)

1. Publish a release to PyPI that includes the `<!-- mcp-name: io.github.jersobh/epochdb -->` marker in `README.md` (and make sure `server.json` `version` matches `pyproject.toml`).
2. Install the official publisher CLI and authenticate via GitHub:
   ```bash
   brew install mcp-publisher   # or download from github.com/modelcontextprotocol/registry
   mcp-publisher login github
   ```
3. Publish from the repository root:
   ```bash
   mcp-publisher publish
   ```

### 2. Smithery (`smithery.ai`)

1. Push `smithery.yaml` to `main` on `github.com/jersobh/epochdb`.
2. Connect the repository at [smithery.ai/new](https://smithery.ai/new) — Smithery will auto-detect `smithery.yaml` and expose the `configSchema` UI.

### 3. Glama (`glama.ai/mcp/servers`)

1. Push `glama.json` to `main` on `github.com/jersobh/epochdb`.
2. Submit `https://github.com/jersobh/epochdb` on Glama and claim ownership using your GitHub account (`jersobh`).
3. If you want Glama's hosted container inspection, point it at [`integrations/mcp/Dockerfile`](./Dockerfile).

---

## Release Checklist

When bumping `epochdb` in `pyproject.toml`:
1. Update both `"version"` fields in [`server.json`](../../server.json) to match `pyproject.toml`.
2. Tag and release to PyPI (`vX.Y.Z`).
3. Run `mcp-publisher publish` (or add a job in `.github/workflows/publish.yml`).
