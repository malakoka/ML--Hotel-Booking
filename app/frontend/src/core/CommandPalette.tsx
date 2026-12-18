import { AnimatePresence, motion } from "framer-motion";
import { Search } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";

import { Icon, cx } from "../ui/kit";
import type { FeatureManifest } from "./types";

export function CommandPalette({ features, open, onClose }: { features: FeatureManifest[]; open: boolean; onClose: () => void }) {
  const navigate = useNavigate();
  const [query, setQuery] = useState("");
  const [cursor, setCursor] = useState(0);

  const results = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return features.filter((f) => !needle || `${f.title} ${f.description} ${f.group}`.toLowerCase().includes(needle));
  }, [features, query]);

  useEffect(() => {
    if (open) {
      setQuery("");
      setCursor(0);
    }
  }, [open]);

  const go = (feature: FeatureManifest) => {
    navigate(`/${feature.id}`);
    onClose();
  };

  const onKey = (event: React.KeyboardEvent) => {
    if (event.key === "ArrowDown") setCursor((c) => Math.min(c + 1, results.length - 1));
    else if (event.key === "ArrowUp") setCursor((c) => Math.max(c - 1, 0));
    else if (event.key === "Enter" && results[cursor]) go(results[cursor]);
    else if (event.key === "Escape") onClose();
    else return;
    event.preventDefault();
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 grid place-items-start justify-center bg-black/50 pt-[18vh] backdrop-blur-sm"
          onClick={onClose}
        >
          <motion.div
            initial={{ scale: 0.96, y: -8 }}
            animate={{ scale: 1, y: 0 }}
            exit={{ scale: 0.96, opacity: 0 }}
            onClick={(event) => event.stopPropagation()}
            className="glass w-[34rem] max-w-[92vw] overflow-hidden rounded-2xl bg-bg/80"
          >
            <div className="flex items-center gap-3 border-b border-line px-4">
              <Search className="h-4 w-4 text-muted" />
              <input
                autoFocus
                value={query}
                onChange={(event) => {
                  setQuery(event.target.value);
                  setCursor(0);
                }}
                onKeyDown={onKey}
                placeholder="Jump to a module…"
                className="h-12 flex-1 bg-transparent text-sm outline-none placeholder:text-muted"
              />
            </div>
            <ul className="scroll-thin max-h-80 overflow-y-auto p-2">
              {results.map((feature, index) => (
                <li key={feature.id}>
                  <button
                    onMouseEnter={() => setCursor(index)}
                    onClick={() => go(feature)}
                    className={cx("flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left", index === cursor && "bg-white/8")}
                  >
                    <Icon name={feature.icon} className="h-4 w-4 text-muted" />
                    <span className="text-sm font-medium">{feature.title}</span>
                    <span className="ml-auto text-xs text-muted">{feature.description}</span>
                  </button>
                </li>
              ))}
              {!results.length && <li className="px-3 py-6 text-center text-sm text-muted">No matching module</li>}
            </ul>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
