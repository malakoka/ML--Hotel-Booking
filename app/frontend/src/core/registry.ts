import { lazy, type ComponentType, type LazyExoticComponent } from "react";

import type { FeatureModule } from "./types";

// Dropping a folder into src/features/ with an index.ts is all it takes to add a UI module.
const found = import.meta.glob<{ default: FeatureModule }>("../features/*/index.ts", { eager: true });

export const uiPages: Record<string, LazyExoticComponent<ComponentType>> = Object.fromEntries(
  Object.values(found).map(({ default: module }) => [module.id, lazy(module.page)]),
);
