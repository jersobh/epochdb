import { ItemView, TFile, WorkspaceLeaf } from "obsidian";
import type { EpochDBClient } from "./client";
import {
  type EntityGraph,
  type EpochMemoryAtom,
  extractMemoryText,
  extractNotePath,
} from "./types";

export const EPOCHDB_SIDEBAR_VIEW = "epochdb-context-view";

export class EpochDBSidebarView extends ItemView {
  private client: EpochDBClient;
  private defaultK: () => number;

  constructor(leaf: WorkspaceLeaf, client: EpochDBClient, defaultK: () => number) {
    super(leaf);
    this.client = client;
    this.defaultK = defaultK;
  }

  getViewType(): string {
    return EPOCHDB_SIDEBAR_VIEW;
  }

  getDisplayText(): string {
    return "EpochDB Context";
  }

  getIcon(): string {
    return "brain-circuit";
  }

  async onOpen(): Promise<void> {
    this.registerEvent(
      this.app.workspace.on("active-leaf-change", () => {
        void this.refresh();
      })
    );
    await this.refresh();
  }

  async refresh(): Promise<void> {
    const container = this.containerEl.children[1];
    if (!container) return;
    container.empty();
    container.addClass("epochdb-sidebar");

    const header = container.createDiv({ cls: "epochdb-sidebar-header" });
    header.createEl("h4", { text: "EpochDB Context" });
    const refreshBtn = header.createEl("button", { text: "Refresh", cls: "epochdb-small-btn" });
    refreshBtn.addEventListener("click", () => void this.refresh());

    const activeFile = this.app.workspace.getActiveFile();
    if (!activeFile) {
      container.createEl("p", {
        text: "Open a note to view related memories, entities, and timeline.",
        cls: "epochdb-empty-state",
      });
      return;
    }

    container.createEl("div", {
      text: `Active: ${activeFile.basename}`,
      cls: "epochdb-active-note",
    });

    const body = container.createDiv({ cls: "epochdb-sidebar-body" });
    body.createEl("p", { text: "Loading from EpochDB...", cls: "epochdb-empty-state" });

    try {
      const [related, graph, timeline] = await Promise.all([
        this.client.query(activeFile.basename, this.defaultK()),
        this.client.entityGraph(activeFile.basename, 1).catch((): EntityGraph => ({
          nodes: [],
          edges: [],
        })),
        this.client.getTimeline(activeFile.basename).catch((): EpochMemoryAtom[] => []),
      ]);

      body.empty();
      this.renderRelated(body, related, activeFile.path);
      this.renderGraph(body, graph);
      this.renderTimeline(body, timeline);
    } catch (err) {
      body.empty();
      const msg = err instanceof Error ? err.message : String(err);
      body.createEl("p", {
        text: `Could not reach EpochDB server: ${msg}`,
        cls: "epochdb-error",
      });
    }
  }

  private renderRelated(
    parent: HTMLElement,
    memories: EpochMemoryAtom[],
    currentPath: string
  ): void {
    const section = parent.createDiv({ cls: "epochdb-section" });
    section.createEl("h5", { text: "Related Memories" });
    const filtered = memories.filter((m) => extractNotePath(m) !== currentPath);

    if (filtered.length === 0) {
      section.createEl("p", { text: "No related memories yet.", cls: "epochdb-empty-state" });
      return;
    }

    for (const mem of filtered.slice(0, 6)) {
      const item = section.createDiv({ cls: "epochdb-sidebar-item" });
      const notePath = extractNotePath(mem);
      const title =
        (typeof mem.metadata?.obsidian_title === "string" && mem.metadata.obsidian_title) ||
        notePath ||
        mem.id.slice(0, 10);

      const titleEl = item.createEl("div", { text: title, cls: "epochdb-result-title" });
      if (notePath) {
        titleEl.addClass("is-clickable");
        titleEl.addEventListener("click", () => {
          const target = this.app.vault.getAbstractFileByPath(notePath);
          if (target instanceof TFile) {
            void this.app.workspace.getLeaf(false).openFile(target);
          }
        });
      }

      const text = extractMemoryText(mem);
      item.createEl("div", {
        text: text.length > 140 ? `${text.slice(0, 140)}…` : text,
        cls: "epochdb-result-preview",
      });
    }
  }

  private renderGraph(parent: HTMLElement, graph: EntityGraph): void {
    const section = parent.createDiv({ cls: "epochdb-section" });
    section.createEl("h5", { text: "Connected Entities" });

    if (!graph.nodes || graph.nodes.length === 0) {
      section.createEl("p", { text: "No entity links found.", cls: "epochdb-empty-state" });
      return;
    }

    const pills = section.createDiv({ cls: "epochdb-triples" });
    for (const node of graph.nodes.slice(0, 15)) {
      const label = typeof node === "string" ? node : node.id;
      pills.createEl("span", { text: label, cls: "epochdb-triple-pill" });
    }
  }

  private renderTimeline(parent: HTMLElement, timeline: EpochMemoryAtom[]): void {
    const section = parent.createDiv({ cls: "epochdb-section" });
    section.createEl("h5", { text: "Entity Timeline" });

    if (timeline.length === 0) {
      section.createEl("p", { text: "No timeline entries yet.", cls: "epochdb-empty-state" });
      return;
    }

    for (const entry of timeline.slice(-6).reverse()) {
      const row = section.createDiv({ cls: "epochdb-sidebar-item" });
      const ts = entry.created_at
        ? new Date(entry.created_at * 1000).toLocaleString()
        : "unknown time";
      row.createEl("div", { text: ts, cls: "epochdb-badge" });
      const text = extractMemoryText(entry);
      row.createEl("div", {
        text: text.length > 120 ? `${text.slice(0, 120)}…` : text,
        cls: "epochdb-result-preview",
      });
    }
  }
}
