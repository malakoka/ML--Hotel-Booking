import type { FeatureModule } from "../../core/types";

export default { id: "lab", page: () => import("./LabPage") } satisfies FeatureModule;
