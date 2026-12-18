import type { FeatureModule } from "../../core/types";

export default { id: "cancellation", page: () => import("./CancellationPage") } satisfies FeatureModule;
