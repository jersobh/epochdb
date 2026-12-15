import { App, Notice, TFile, getAllTags } from "obsidian";
import type { EpochDBClient } from "./client";
import type { EpochDBSettings, SyncRecord } from "./types";

const WIKILINK_RE = /\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]/g;

export class VaultSyncManager {
  private app: App;
  private client: EpochDBClient;
  private getSettings: () => EpochDBSettings;
  private syncIndex: Record<string, SyncRecord>;
  private persist: () => Promise<void>;
  private pendingTimers = new Map<string, number>();

  constructor(
    app: App,
    client: EpochDBClient,
    getSettings: () => EpochDBSettings,
    syncIndex: Record<string, SyncRecord>,
    persist: () => Promise<void>
  ) {
    this.app = app;
    this.client = client;
    this.getSettings = getSettings;
    this.syncIndex = syncIndex;
    this.persist = persist;
  }

  isExcluded(path: string): boolean {
    const excluded = this.getSettings().excludedFolders;
    return excluded.some((folder) => {
      const normalized = folder.replace(/^\/+|\/+$/g, "");
      if (!normalized) return false;
      return path === normalized || path.startsWith(`${normalized}/`);
    });
  }

  scheduleSync(file: TFile): void {
    if (file.extension !== "md" || this.isExcluded(file.path)) return;
    const existing = this.pendingTimers.get(file.path);
    if (existing !== undefined) {
      window.clearTimeout(existing);
    }
    const timer = window.setTimeout(() => {
      this.pendingTimers.delete(file.path);
      void this.syncFile(file).catch((err) => {
        console.error(`[EpochDB] Auto-sync failed for ${file.path}:`, err);
      });
    }, this.getSettings().syncDebounceMs);
    this.pendingTimers.set(file.path, timer);
  }

  clearTimers(): void {
    for (const timer of this.pendingTimers.values()) {
      window.clearTimeout(timer);
    }
    this.pendingTimers.clear();
  }

  private extractWikilinkTriples(title: string, content: string): Array<[string, string, string]> {
    const seen = new Set<string>();
    const triples: Array<[string, string, string]> = [];
    let match: RegExpExecArray | null;
    WIKILINK_RE.lastIndex = 0;
    while ((match = WIKILINK_RE.exec(content)) !== null) {
      const target = match[1].trim();
      if (target && target !== title && !seen.has(target)) {
        seen.add(target);
        triples.push([title, "links_to", target]);
      }
    }
    return triples;
  }

  async syncFile(file: TFile, force = false): Promise<boolean> {
    if (file.extension !== "md" || this.isExcluded(file.path)) return false;

    const prev = this.syncIndex[file.path];
    if (!force && prev && prev.mtime === file.stat.mtime) {
      return false;
    }

    const raw = await this.app.vault.cachedRead(file);
    const trimmed = raw.trim();
    if (!trimmed) return false;

    const cache = this.app.metadataCache.getFileCache(file);
    const tags = cache ? getAllTags(cache) ?? [] : [];
    const triples = this.extractWikilinkTriples(file.basename, trimmed);
    for (const tag of tags) {
      triples.push([file.basename, "has_tag", tag.replace(/^#/, "")]);
    }

    const metadata: Record<string, unknown> = {
      source: "obsidian",
      obsidian_path: file.path,
      obsidian_title: file.basename,
      tags: tags.map((t) => t.replace(/^#/, "")),
      triples,
    };

    const text = `# ${file.basename}\n\n${trimmed}`;

    if (prev?.atomId) {
      await this.client.update(prev.atomId, text, metadata);
      this.syncIndex[file.path] = { atomId: prev.atomId, mtime: file.stat.mtime };
    } else {
      const atomId = await this.client.remember(text, metadata);
      this.syncIndex[file.path] = { atomId, mtime: file.stat.mtime };
    }

    await this.persist();
    return true;
  }

  async handleDelete(path: string): Promise<void> {
    const prev = this.syncIndex[path];
    if (!prev) return;
    try {
      await this.client.delete(prev.atomId, false);
    } catch (err) {
      console.error(`[EpochDB] Failed to delete ${path}:`, err);
    }
    delete this.syncIndex[path];
    await this.persist();
  }

  async handleRename(file: TFile, oldPath: string): Promise<void> {
    const prev = this.syncIndex[oldPath];
    if (prev) {
      delete this.syncIndex[oldPath];
      this.syncIndex[file.path] = prev;
      await this.persist();
    }
    await this.syncFile(file, true);
  }

  async syncVault(force = false): Promise<{ synced: number; skipped: number; errors: number }> {
    const files = this.app.vault.getMarkdownFiles().filter((f) => !this.isExcluded(f.path));
    let synced = 0;
    let skipped = 0;
    let errors = 0;

    const notice = new Notice(`EpochDB: Syncing ${files.length} notes...`, 0);
    try {
      for (let i = 0; i < files.length; i++) {
        try {
          const didSync = await this.syncFile(files[i], force);
          if (didSync) synced++;
          else skipped++;
        } catch (err) {
          errors++;
          console.error(`[EpochDB] Failed syncing ${files[i].path}:`, err);
        }
        if ((i + 1) % 10 === 0 || i + 1 === files.length) {
          notice.setMessage(`EpochDB: ${i + 1}/${files.length} processed (${synced} synced)...`);
        }
      }
      await this.client.flush().catch(() => {});
    } finally {
      notice.hide();
    }

    new Notice(
      `EpochDB sync complete: ${synced} synced, ${skipped} unchanged${errors ? `, ${errors} errors` : ""}.`
    );
    return { synced, skipped, errors };
  }
}
