import { Moon, Search, Sun } from "lucide-react";

import { useTheme } from "./theme";

export function Header({ title, onSearch }: { title: string; onSearch: () => void }) {
  const { theme, toggle } = useTheme();

  return (
    <header className="flex h-16 shrink-0 items-center gap-3 px-2">
      <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
      <div className="ml-auto flex items-center gap-3">
        <button
          onClick={onSearch}
          className="glass flex items-center gap-2 rounded-xl px-3 py-2 text-xs text-muted hover:text-fg"
        >
          <Search className="h-3.5 w-3.5" /> Search
          <kbd className="rounded border border-line px-1.5 py-0.5 text-[10px]">Ctrl K</kbd>
        </button>
        <button onClick={toggle} aria-label="Toggle theme" className="glass grid h-9 w-9 place-items-center rounded-xl text-muted hover:text-fg">
          {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </button>
      </div>
    </header>
  );
}
