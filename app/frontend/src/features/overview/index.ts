import type { FeatureModule } from "../../core/types";

export default {
  id: "overview",
  page: () => import("./OverviewPage"),
} satisfies FeatureModule;
