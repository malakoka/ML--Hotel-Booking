import type { ComponentType } from "react";

/** What the backend registry publishes for each feature (single source for nav). */
export interface FeatureManifest {
  id: string;
  title: string;
  icon: string;
  group: string;
  order: number;
  accent: string;
  description: string;
}

export interface Meta {
  title: string;
  subtitle: string;
  repository: string;
  features: FeatureManifest[];
  failed: { id: string; error: string }[];
}

/** Contract every folder in src/features/<id>/index.ts must default-export. */
export interface FeatureModule {
  id: string;
  page: () => Promise<{ default: ComponentType }>;
}

export type ArtifactStatus = "ready" | "missing" | "locked";

export interface Artifact {
  id: string;
  label: string;
  task: string;
  status: ArtifactStatus;
  detail: string;
  updated: string | null;
  hint: string | null;
}
