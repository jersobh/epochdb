import { App, Modal, Notice, TFile } from "obsidian";
import type { EpochDBClient } from "./client";
import {
  type EpochMemoryAtom,
  extractMemoryText,
  extractNotePath,
} from "./types";

export type SearchMode = "query" | "multi_hop";

export class EpochDBSearchModal extends Modal {
  private client: EpochDBClient;
  private mode: SearchMode;
  private defaultK: number;
  private multiHopDepth: number;
  private resultsEl!: HTMLElement;
  private inputEl!: HTMLInputElement;
  private modeBtnEl!: HTMLButtonElement;

  constructor(
    app: App,
    client: EpochDBClient,
    mode: SearchMode,
    defaultK: number,
    multiHopDepth: number
  ) {
    super(app);
    this.client = client;
    this.mode = mode;
    this.defaultK = defaultK;
    this.multiHopDepth = multiHopDepth;
  }

  onOpen(): void {
    const { contentEl } = this;
    contentEl.empty();
    contentEl.addClass("epochdb-search-modal");

    contentEl.createEl("h2", { text: "Search EpochDB" });

    const controls = contentEl.createDiv({ cls: "epochdb-search-controls" });
    this.inputEl = controls.createEl("input", {
      type: "text",
      placeholder: "Ask a question or search across notes & entities...",
      cls: "epochdb-search-input",
    });

    this.modeBtnEl = controls.createEl("button", {
      text: this.modeLabel(),
      cls: "epochdb-mode-toggle",
    });
    this.modeBtnEl.addEventListener("click", () => {
      this.mode = this.mode === "query" ? "multi_hop" : "query";
      this.modeBtnEl.setText(this.modeLabel());
      if (this.inputEl.value.trim()) {
        void this.runSearch();
      }
    });

    const searchBtn = controls.createEl("button", {
      text: "Search",
      cls: "mod-cta",
    });
    searchBtn.addEventListener("click", () => void this.runSearch());

    this.inputEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        void this.runSearch();
      }
    });

    this.resultsEl = contentEl.createDiv({ cls: "epochdb-search-results" });
    this.resultsEl.createEl("p", {
      text: "Enter a query and press Enter.",
      cls: "epochdb-empty-state",
    });

    this.inputEl.focus();
  }

  private modeLabel(): string {
    return this.mode === "multi_hop"
      ? `Multi-Hop (${this.multiHopDepth} hops)`
      : "Semantic";
  }

  private async runSearch(): Promise<void> {
    const query = this.inputEl.value.trim();
    if (!query) return;

    this.resultsEl.empty();
    this.resultsEl.createEl("p", { text: "Searching EpochDB...", cls: "epochdb-empty-state" });

    try {
      const memories: EpochMemoryAtom[] =
        this.mode === "multi_hop"
          ? await this.client.multiHop(query, this.multiHopDepth, this.defaultK)
          : await this.client.query(query, this.defaultK);

      this.renderResults(memories);
    } catch (err) {
      this.resultsEl.empty();
      const msg = err instanceof Error ? err.message : String(err);
      this.resultsEl.createEl("p", {
        text: `Search failed: ${msg}`,
        cls: "epochdb-error",
      });
    }
  }

  private renderResults(memories: EpochMemoryAtom[]): void {
    this.resultsEl.empty();
    if (memories.length === 0) {
      this.resultsEl.createEl("p", {
        text: "No matching memories found.",
        cls: "epochdb-empty-state",
      });
      return;
    }

    for (const mem of memories) {
      const card = this.resultsEl.createDiv({ cls: "epochdb-result-card" });
      const header = card.createDiv({ cls: "epochdb-result-header" });

      const notePath = extractNotePath(mem);
      const title =
        (typeof mem.metadata?.obsidian_title === "string" && mem.metadata.obsidian_title) ||
        notePath ||
        mem.id.slice(0, 12);

      const titleEl = header.createEl("span", { text: title, cls: "epochdb-result-title" });
      if (notePath) {
        titleEl.addClass("is-clickable");
        titleEl.addEventListener("click", () => {
          const target = this.app.vault.getAbstractFileByPath(notePath);
          if (target instanceof TFile) {
            void this.app.workspace.getLeaf(false).openFile(target);
            this.close();
          } else {
            new Notice(`Note not found in vault: ${notePath}`);
          }
        });
      }

      if (typeof mem.score === "number" && mem.score > 0) {
        header.createEl("span", {
          text: `score ${mem.score.toFixed(3)}`,
          cls: "epochdb-badge",
        });
      }

      const fullText = extractMemoryText(mem);
      const preview = fullText.length > 280 ? `${fullText.slice(0, 280)}…` : fullText;
      card.createEl("p", { text: preview, cls: "epochdb-result-preview" });

      if (mem.triples && mem.triples.length > 0) {
        const triplesEl = card.createDiv({ cls: "epochdb-triples" });
        for (const [s, p, o] of mem.triples.slice(0, 4)) {
          triplesEl.createEl("span", {
            text: `${s} → ${p} → ${o}`,
            cls: "epochdb-triple-pill",
          });
        }
      }
    }
  }

  onClose(): void {
    this.contentEl.empty();
  }
}
