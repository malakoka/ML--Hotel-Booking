import type { FeatureModule } from "../../core/types";

export default { id: "tuning", page: () => import("./TuningPage") } satisfies FeatureModule;
