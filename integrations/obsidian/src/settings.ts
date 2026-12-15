import { App, Notice, PluginSettingTab, Setting } from "obsidian";
import type EpochDBPlugin from "./main";

export class EpochDBSettingTab extends PluginSettingTab {
  private plugin: EpochDBPlugin;

  constructor(app: App, plugin: EpochDBPlugin) {
    super(app, plugin);
    this.plugin = plugin;
  }

  display(): void {
    const { containerEl } = this;
    containerEl.empty();

    containerEl.createEl("h2", { text: "EpochDB Settings" });

    new Setting(containerEl)
      .setName("EpochDB server URL")
      .setDesc(
        "URL of your local or remote EpochDB HTTP server (start locally with: python -m epochdb.api.server --storage-dir ~/.epochdb-obsidian --port 8080)."
      )
      .addText((text) =>
        text
          .setPlaceholder("http://127.0.0.1:8080")
          .setValue(this.plugin.settings.serverUrl)
          .onChange(async (value) => {
            this.plugin.settings.serverUrl = value.trim() || "http://127.0.0.1:8080";
            this.plugin.client.setBaseUrl(this.plugin.settings.serverUrl);
            await this.plugin.savePluginData();
          })
      )
      .addButton((btn) =>
        btn.setButtonText("Test connection").onClick(async () => {
          const ok = await this.plugin.client.health();
          new Notice(
            ok
              ? `Connected to EpochDB at ${this.plugin.settings.serverUrl}`
              : `Could not reach EpochDB at ${this.plugin.settings.serverUrl}`
          );
        })
      );

    new Setting(containerEl)
      .setName("Auto-sync notes on edit")
      .setDesc(
        "Automatically sync Markdown notes, tags, and [[wikilinks]] to EpochDB when created, modified, renamed, or deleted."
      )
      .addToggle((toggle) =>
        toggle.setValue(this.plugin.settings.autoSync).onChange(async (value) => {
          this.plugin.settings.autoSync = value;
          await this.plugin.savePluginData();
        })
      );

    new Setting(containerEl)
      .setName("Auto-sync debounce (ms)")
      .setDesc("Delay after typing stops before syncing a modified note.")
      .addText((text) =>
        text
          .setValue(String(this.plugin.settings.syncDebounceMs))
          .onChange(async (value) => {
            const parsed = Number.parseInt(value, 10);
            if (!Number.isNaN(parsed) && parsed >= 250) {
              this.plugin.settings.syncDebounceMs = parsed;
              await this.plugin.savePluginData();
            }
          })
      );

    new Setting(containerEl)
      .setName("Default search results (k)")
      .setDesc("Number of memories returned by semantic and multi-hop queries.")
      .addSlider((slider) =>
        slider
          .setLimits(3, 25, 1)
          .setValue(this.plugin.settings.defaultK)
          .setDynamicTooltip()
          .onChange(async (value) => {
            this.plugin.settings.defaultK = value;
            await this.plugin.savePluginData();
          })
      );

    new Setting(containerEl)
      .setName("Multi-hop depth")
      .setDesc("Number of knowledge graph hops to traverse during multi-hop search.")
      .addSlider((slider) =>
        slider
          .setLimits(1, 4, 1)
          .setValue(this.plugin.settings.multiHopDepth)
          .setDynamicTooltip()
          .onChange(async (value) => {
            this.plugin.settings.multiHopDepth = value;
            await this.plugin.savePluginData();
          })
      );

    new Setting(containerEl)
      .setName("Excluded folders")
      .setDesc("Comma-separated folder paths to skip during sync.")
      .addText((text) =>
        text
          .setPlaceholder(".obsidian, .trash, .epochdb")
          .setValue(this.plugin.settings.excludedFolders.join(", "))
          .onChange(async (value) => {
            this.plugin.settings.excludedFolders = value
              .split(",")
              .map((s) => s.trim())
              .filter(Boolean);
            await this.plugin.savePluginData();
          })
      );

    new Setting(containerEl)
      .setName("Vault sync")
      .setDesc("Index all Markdown notes in this vault into EpochDB.")
      .addButton((btn) =>
        btn
          .setButtonText("Sync entire vault")
          .setCta()
          .onClick(async () => {
            await this.plugin.syncManager.syncVault(false);
          })
      )
      .addButton((btn) =>
        btn.setButtonText("Force re-sync all").onClick(async () => {
          await this.plugin.syncManager.syncVault(true);
        })
      );
  }
}
