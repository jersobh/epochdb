# EpochDB for Obsidian

An Obsidian Community Plugin that connects your vault to a local (or remote) **EpochDB** HTTP server for:

- **Automatic Vault Sync** — Syncs `.md` notes on create, modify, rename, and delete, converting `[[wikilinks]]` and `#tags` into EpochDB Knowledge Graph triples.
- **Semantic & Multi-Hop Search Modal** — Query your vault by meaning or traverse multi-hop entity relationships, clicking any result to jump directly to the note.
- **Context & Timeline Sidebar** — Live right-sidebar panel showing related memories, connected entities (`entity_graph`), and chronological entity history (`get_timeline`) for the currently open note.

---

## 1. Start the Local EpochDB HTTP Server

```bash
uvx --from "epochdb[embeddings,extraction]" python -m epochdb.api.server \
  --storage-dir ~/.epochdb-obsidian \
  --host 127.0.0.1 \
  --port 8080
```

Defaults used automatically:
- `EMBEDDING_MODEL=jersobh/epochdb-embed` (`EMBEDDING_DIM=384`)
- `EPOCHDB_EXTRACTION_MODEL=jersobh/epochdb-extractor`

---

## 2. Build & Install Locally in Your Vault

```bash
cd integrations/obsidian
npm install
npm run build
```

Copy `main.js`, `manifest.json`, and `styles.css` into your vault's plugin folder:

```bash
mkdir -p /path/to/your-vault/.obsidian/plugins/epochdb
cp main.js manifest.json styles.css /path/to/your-vault/.obsidian/plugins/epochdb/
```

Then in Obsidian:
1. **Settings → Community plugins → Reload plugins** and enable **EpochDB**.
2. Open **Settings → EpochDB**, click **Test connection**, then **Sync entire vault**.

---

## 3. Publishing to the Obsidian Community Plugins Directory

Obsidian Community Plugins require a dedicated public GitHub repository (e.g. `jersobh/obsidian-epochdb`) with `manifest.json`, `main.js`, and `styles.css` attached to a GitHub Release matching `manifest.json`'s `version`:

1. Copy `integrations/obsidian/` into `https://github.com/jersobh/obsidian-epochdb`.
2. Build `main.js` and create a GitHub Release tagged `0.1.0` with `main.js`, `manifest.json`, and `styles.css` uploaded as release assets.
3. Open a PR adding your plugin entry to `community-plugins.json` in `obsidianmd/obsidian-releases`.
