import { motion } from "framer-motion";
import { PanelLeftClose, PanelLeftOpen, Sparkles } from "lucide-react";
import { NavLink } from "react-router-dom";

import { Icon, cx } from "../ui/kit";
import type { FeatureManifest } from "./types";

export function Sidebar({
  features,
  title,
  collapsed,
  onToggle,
}: {
  features: FeatureManifest[];
  title: string;
  collapsed: boolean;
  onToggle: () => void;
}) {
  const groups = [...new Set(features.map((f) => f.group))];

  return (
    <motion.aside
      animate={{ width: collapsed ? 76 : 264 }}
      transition={{ type: "spring", stiffness: 260, damping: 30 }}
      className="glass relative z-10 m-3 mr-0 flex shrink-0 flex-col overflow-hidden rounded-2xl"
    >
      <div className="flex h-16 items-center gap-3 px-4">
        <div className="grid h-10 w-10 shrink-0 place-items-center rounded-xl bg-gradient-to-br from-accent to-accent-2 shadow-lg shadow-accent/30">
          <Sparkles className="h-5 w-5 text-white" />
        </div>
        {!collapsed && <span className="text-gradient truncate text-base font-semibold">{title}</span>}
      </div>

      <nav className="scroll-thin flex-1 space-y-5 overflow-y-auto px-3 py-3">
        {groups.map((group) => (
          <div key={group}>
            {!collapsed && <p className="mb-1.5 px-3 text-[10px] font-semibold tracking-[0.18em] text-muted uppercase">{group}</p>}
            <div className="space-y-1">
              {features
                .filter((f) => f.group === group)
                .map((feature) => (
                  <NavLink key={feature.id} to={`/${feature.id}`} title={feature.title} data-accent={feature.accent}>
                    {({ isActive }) => (
                      <div
                        className={cx(
                          "relative flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors",
                          isActive ? "text-fg" : "text-muted hover:bg-white/5 hover:text-fg",
                        )}
                      >
                        {isActive && (
                          <motion.span
                            layoutId="nav-active"
                            className="absolute inset-0 rounded-xl bg-accent/15 ring-1 ring-accent/40"
                            transition={{ type: "spring", stiffness: 380, damping: 32 }}
                          />
                        )}
                        <Icon name={feature.icon} className={cx("relative h-[18px] w-[18px] shrink-0", isActive && "text-accent")} />
                        {!collapsed && <span className="relative truncate">{feature.title}</span>}
                      </div>
                    )}
                  </NavLink>
                ))}
            </div>
          </div>
        ))}
      </nav>

      <button
        onClick={onToggle}
        className="m-3 flex items-center justify-center gap-2 rounded-xl py-2 text-xs text-muted hover:bg-white/5 hover:text-fg"
      >
        {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <><PanelLeftClose className="h-4 w-4" /> Collapse</>}
      </button>
    </motion.aside>
  );
}
