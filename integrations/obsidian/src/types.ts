export interface EpochDBSettings {
  serverUrl: string;
  autoSync: boolean;
  syncDebounceMs: number;
  defaultK: number;
  multiHopDepth: number;
  excludedFolders: string[];
}

export const DEFAULT_SETTINGS: EpochDBSettings = {
  serverUrl: "http://127.0.0.1:8080",
  autoSync: true,
  syncDebounceMs: 2500,
  defaultK: 8,
  multiHopDepth: 2,
  excludedFolders: [".obsidian", ".trash", ".epochdb"],
};

export interface SyncRecord {
  atomId: string;
  mtime: number;
}

export interface PluginPersistedData {
  settings: EpochDBSettings;
  syncIndex: Record<string, SyncRecord>;
}

export interface EpochMemoryAtom {
  id: string;
  payload: unknown;
  text?: string;
  metadata?: Record<string, unknown>;
  triples?: Array<[string, string, string]>;
  created_at?: number;
  score?: number;
  memory_type?: string;
}

export interface EntityGraph {
  nodes: Array<string | { id: string; types?: string[] }>;
  edges: Array<{ source?: string; target?: string; predicate?: string; [key: string]: unknown }>;
}

export function extractMemoryText(atom: EpochMemoryAtom): string {
  if (typeof atom.text === "string" && atom.text.length > 0) {
    return atom.text;
  }
  if (typeof atom.payload === "string") {
    return atom.payload;
  }
  if (atom.payload && typeof atom.payload === "object" && "description" in atom.payload) {
    const desc = (atom.payload as { description?: unknown }).description;
    if (typeof desc === "string") return desc;
  }
  return JSON.stringify(atom.payload ?? "");
}

export function extractNotePath(atom: EpochMemoryAtom): string | null {
  const path = atom.metadata?.obsidian_path;
  return typeof path === "string" && path.length > 0 ? path : null;
}
