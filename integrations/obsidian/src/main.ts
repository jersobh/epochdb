import { Notice, Plugin, TFile } from "obsidian";
import { EpochDBClient } from "./client";
import { EpochDBSearchModal } from "./search-modal";
import { EpochDBSettingTab } from "./settings";
import { EPOCHDB_SIDEBAR_VIEW, EpochDBSidebarView } from "./sidebar-view";
import { VaultSyncManager } from "./sync";
import {
  DEFAULT_SETTINGS,
  type EpochDBSettings,
  type PluginPersistedData,
  type SyncRecord,
} from "./types";

export default class EpochDBPlugin extends Plugin {
  settings: EpochDBSettings = { ...DEFAULT_SETTINGS };
  syncIndex: Record<string, SyncRecord> = {};
  client!: EpochDBClient;
  syncManager!: VaultSyncManager;

  async onload(): Promise<void> {
    await this.loadPluginData();

    this.client = new EpochDBClient(this.settings.serverUrl);
    this.syncManager = new VaultSyncManager(
      this.app,
      this.client,
      () => this.settings,
      this.syncIndex,
      () => this.savePluginData()
    );

    this.registerView(
      EPOCHDB_SIDEBAR_VIEW,
      (leaf) => new EpochDBSidebarView(leaf, this.client, () => this.settings.defaultK)
    );

    this.addRibbonIcon("brain-circuit", "Search EpochDB", () => {
      new EpochDBSearchModal(
        this.app,
        this.client,
        "query",
        this.settings.defaultK,
        this.settings.multiHopDepth
      ).open();
    });

    this.addCommand({
      id: "epochdb-search",
      name: "Search EpochDB (semantic)",
      callback: () => {
        new EpochDBSearchModal(
          this.app,
          this.client,
          "query",
          this.settings.defaultK,
          this.settings.multiHopDepth
        ).open();
      },
    });

    this.addCommand({
      id: "epochdb-multi-hop-search",
      name: "Multi-hop search EpochDB",
      callback: () => {
        new EpochDBSearchModal(
          this.app,
          this.client,
          "multi_hop",
          this.settings.defaultK,
          this.settings.multiHopDepth
        ).open();
      },
    });

    this.addCommand({
      id: "epochdb-sync-current-note",
      name: "Sync current note to EpochDB",
      callback: async () => {
        const file = this.app.workspace.getActiveFile();
        if (!file) {
          new Notice("EpochDB: No active note to sync.");
          return;
        }
        try {
          await this.syncManager.syncFile(file, true);
          new Notice(`EpochDB: Synced "${file.basename}".`);
        } catch (err) {
          new Notice(`EpochDB sync failed: ${err instanceof Error ? err.message : String(err)}`);
        }
      },
    });

    this.addCommand({
      id: "epochdb-sync-vault",
      name: "Sync entire vault to EpochDB",
      callback: async () => {
        await this.syncManager.syncVault(false);
      },
    });

    this.addCommand({
      id: "epochdb-open-sidebar",
      name: "Open EpochDB Context sidebar",
      callback: async () => {
        await this.activateSidebar();
      },
    });

    this.registerEvent(
      this.app.vault.on("create", (file) => {
        if (this.settings.autoSync && file instanceof TFile) {
          this.syncManager.scheduleSync(file);
        }
      })
    );

    this.registerEvent(
      this.app.vault.on("modify", (file) => {
        if (this.settings.autoSync && file instanceof TFile) {
          this.syncManager.scheduleSync(file);
        }
      })
    );

    this.registerEvent(
      this.app.vault.on("delete", (file) => {
        if (this.settings.autoSync && file instanceof TFile) {
          void this.syncManager.handleDelete(file.path);
        }
      })
    );

    this.registerEvent(
      this.app.vault.on("rename", (file, oldPath) => {
        if (this.settings.autoSync && file instanceof TFile) {
          void this.syncManager.handleRename(file, oldPath);
        }
      })
    );

    this.addSettingTab(new EpochDBSettingTab(this.app, this));
  }

  onunload(): void {
    this.syncManager?.clearTimers();
  }

  async activateSidebar(): Promise<void> {
    const { workspace } = this.app;
    let leaf = workspace.getLeavesOfType(EPOCHDB_SIDEBAR_VIEW)[0];
    if (!leaf) {
      const rightLeaf = workspace.getRightLeaf(false);
      if (rightLeaf) {
        await rightLeaf.setViewState({ type: EPOCHDB_SIDEBAR_VIEW, active: true });
        leaf = rightLeaf;
      }
    }
    if (leaf) {
      workspace.revealLeaf(leaf);
    }
  }

  async loadPluginData(): Promise<void> {
    const raw = (await this.loadData()) as Partial<PluginPersistedData> | null;
    this.settings = {
      ...DEFAULT_SETTINGS,
      ...(raw?.settings ?? {}),
    };
    this.syncIndex = raw?.syncIndex ?? {};
  }

  async savePluginData(): Promise<void> {
    const payload: PluginPersistedData = {
      settings: this.settings,
      syncIndex: this.syncIndex,
    };
    await this.saveData(payload);
  }
}
