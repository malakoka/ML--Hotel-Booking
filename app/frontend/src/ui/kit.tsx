import { motion } from "framer-motion";
import { icons } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { animate } from "framer-motion";

export function cx(...parts: (string | false | null | undefined)[]) {
  return parts.filter(Boolean).join(" ");
}

export function Icon({ name, className }: { name: string; className?: string }) {
  const Glyph = icons[name as keyof typeof icons] ?? icons.Circle;
  return <Glyph className={className} />;
}

export function Card({ children, className, delay = 0 }: { children: ReactNode; className?: string; delay?: number }) {
  return (
    <motion.section
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, delay, ease: [0.22, 1, 0.36, 1] }}
      className={cx("glass rounded-2xl p-5", className)}
    >
      {children}
    </motion.section>
  );
}

export function CardTitle({ children, hint }: { children: ReactNode; hint?: ReactNode }) {
  return (
    <div className="mb-4 flex items-center justify-between gap-3">
      <h3 className="text-sm font-semibold tracking-wide text-muted uppercase">{children}</h3>
      {hint}
    </div>
  );
}

const tones = {
  ok: "bg-emerald-500/15 text-emerald-400 ring-emerald-500/30",
  warn: "bg-amber-500/15 text-amber-400 ring-amber-500/30",
  bad: "bg-rose-500/15 text-rose-400 ring-rose-500/30",
  neutral: "bg-white/5 text-muted ring-line",
} as const;

export function Badge({ tone = "neutral", children }: { tone?: keyof typeof tones; children: ReactNode }) {
  return (
    <span className={cx("inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1", tones[tone])}>
      {children}
    </span>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx("skeleton rounded-xl", className)} />;
}

export function AnimatedNumber({ value, format = (n: number) => Math.round(n).toLocaleString() }: { value: number; format?: (n: number) => string }) {
  const [shown, setShown] = useState(0);

  useEffect(() => {
    const controls = animate(0, value, { duration: 1.1, ease: "easeOut", onUpdate: setShown });
    return () => controls.stop();
  }, [value]);

  return <>{format(shown)}</>;
}

export function Stat({ label, children, sub, icon, delay }: { label: string; children: ReactNode; sub?: ReactNode; icon: string; delay?: number }) {
  return (
    <Card delay={delay} className="relative overflow-hidden">
      <div className="absolute -top-8 -right-8 h-28 w-28 rounded-full bg-accent/20 blur-2xl" />
      <div className="flex items-center justify-between text-muted">
        <span className="text-xs font-semibold tracking-wider uppercase">{label}</span>
        <Icon name={icon} className="h-4 w-4 text-accent" />
      </div>
      <div className="mt-3 text-3xl font-semibold tracking-tight">{children}</div>
      {sub && <div className="mt-1 text-xs text-muted">{sub}</div>}
    </Card>
  );
}
