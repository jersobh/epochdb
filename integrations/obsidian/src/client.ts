import { requestUrl } from "obsidian";
import type { EntityGraph, EpochMemoryAtom } from "./types";

export class EpochDBClient {
  private baseUrl: string;

  constructor(baseUrl: string) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  setBaseUrl(baseUrl: string): void {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  private async post<T>(path: string, body: Record<string, unknown> = {}): Promise<T> {
    const response = await requestUrl({
      url: `${this.baseUrl}${path}`,
      method: "POST",
      contentType: "application/json",
      body: JSON.stringify(body),
      throw: false,
    });

    if (response.status >= 400) {
      let detail = response.text;
      try {
        const parsed = response.json as { error?: string };
        if (parsed?.error) detail = parsed.error;
      } catch {
        // Keep raw text
      }
      throw new Error(`EpochDB ${path} failed (${response.status}): ${detail}`);
    }

    return response.json as T;
  }

  async health(): Promise<boolean> {
    try {
      const res = await requestUrl({
        url: `${this.baseUrl}/health`,
        method: "GET",
        throw: false,
      });
      if (res.status === 200) return true;
    } catch {
      // Fallback to /stats for older EpochDB servers without /health
    }
    try {
      await this.stats();
      return true;
    } catch {
      return false;
    }
  }

  async remember(text: string, metadata?: Record<string, unknown>): Promise<string> {
    const res = await this.post<{ atom_id: string }>("/remember", { text, metadata });
    return res.atom_id;
  }

  async update(
    memoryId: string,
    text?: string,
    metadata?: Record<string, unknown>
  ): Promise<void> {
    await this.post<{ status: string }>("/update", {
      memory_id: memoryId,
      text,
      metadata,
    });
  }

  async delete(memoryId: string, hard = false): Promise<void> {
    await this.post<{ status: string }>("/delete", {
      memory_id: memoryId,
      hard,
    });
  }

  async query(
    text: string,
    k = 8,
    filters?: Record<string, unknown>,
    minScore = 0.0
  ): Promise<EpochMemoryAtom[]> {
    const res = await this.post<{ memories: EpochMemoryAtom[] }>("/query", {
      text,
      k,
      filters,
      min_score: minScore,
    });
    return res.memories ?? [];
  }

  async multiHop(
    text: string,
    hops = 2,
    k = 8,
    filters?: Record<string, unknown>
  ): Promise<EpochMemoryAtom[]> {
    const res = await this.post<{ memories: EpochMemoryAtom[] }>("/multi_hop", {
      text,
      hops,
      k,
      filters,
    });
    return res.memories ?? [];
  }

  async getTimeline(entityId?: string): Promise<EpochMemoryAtom[]> {
    const res = await this.post<{ memories: EpochMemoryAtom[] }>("/get_timeline", {
      entity_id: entityId,
    });
    return res.memories ?? [];
  }

  async entityGraph(entityId: string, depth = 2): Promise<EntityGraph> {
    return this.post<EntityGraph>("/entity_graph", {
      entity_id: entityId,
      depth,
    });
  }

  async stats(): Promise<Record<string, unknown>> {
    return this.post<Record<string, unknown>>("/stats", {});
  }

  async flush(): Promise<void> {
    await this.post<{ status: string }>("/flush", {});
  }
}
