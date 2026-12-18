import type { FeatureModule } from "../../core/types";

export default { id: "adr", page: () => import("./AdrPage") } satisfies FeatureModule;
