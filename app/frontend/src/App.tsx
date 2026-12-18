import { AnimatePresence, motion } from "framer-motion";
import { Suspense, useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";

import { Skeleton } from "./ui/kit";
import { useApi } from "./core/api";
import { CommandPalette } from "./core/CommandPalette";
import { FeatureBoundary } from "./core/FeatureBoundary";
import { Header } from "./core/Header";
import { uiPages } from "./core/registry";
import { Sidebar } from "./core/Sidebar";
import type { FeatureManifest, Meta } from "./core/types";

function Page({ feature }: { feature: FeatureManifest }) {
  const Content = uiPages[feature.id];

  if (!Content) {
    return (
      <div className="glass mx-auto mt-16 max-w-md rounded-2xl p-8 text-center text-sm text-muted">
        The backend exposes “{feature.title}”, but no UI module is installed for it.
      </div>
    );
  }

  return (
    <FeatureBoundary name={feature.title}>
      <Suspense fallback={<Skeleton className="h-64 w-full" />}>
        <Content />
      </Suspense>
    </FeatureBoundary>
  );
}

export default function App() {
  const meta = useApi<Meta>("/meta");
  const location = useLocation();
  const [collapsed, setCollapsed] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);

  const features = useMemo(() => meta.data?.features ?? [], [meta.data]);
  const current = features.find((f) => location.pathname.startsWith(`/${f.id}`));

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPaletteOpen((open) => !open);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (meta.isError) {
    return (
      <div className="grid h-full place-items-center p-6 text-center">
        <div className="glass max-w-md rounded-2xl p-8">
          <h1 className="text-lg font-semibold">Backend unreachable</h1>
          <p className="mt-2 text-sm text-muted">Start it with <code>python run_app.py</code>. {meta.error.message}</p>
        </div>
      </div>
    );
  }

  if (!meta.data) {
    return <div className="p-6"><Skeleton className="h-full min-h-[60vh] w-full" /></div>;
  }

  return (
    <div data-accent={current?.accent ?? "violet"} className="relative flex h-full">
      <div className="aurora" />
      <Sidebar features={features} title={meta.data.title} collapsed={collapsed} onToggle={() => setCollapsed((c) => !c)} />

      <div className="relative z-10 flex min-w-0 flex-1 flex-col px-5 pb-5">
        <Header title={current?.title ?? meta.data.title} onSearch={() => setPaletteOpen(true)} />
        <main className="scroll-thin min-h-0 flex-1 overflow-y-auto pr-1">
          <AnimatePresence mode="wait">
            <motion.div
              key={current?.id}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.25 }}
            >
              <Routes location={location}>
                {features.map((feature) => (
                  <Route key={feature.id} path={`${feature.id}/*`} element={<Page feature={feature} />} />
                ))}
                <Route path="*" element={features[0] ? <Navigate to={`/${features[0].id}`} replace /> : null} />
              </Routes>
            </motion.div>
          </AnimatePresence>
        </main>
      </div>

      <CommandPalette features={features} open={paletteOpen} onClose={() => setPaletteOpen(false)} />
    </div>
  );
}
