import { RotateCcw } from "lucide-react";
import { useEffect, useState } from "react";

import { useApi } from "../core/api";
import { Card, CardTitle, Skeleton, cx } from "../ui/kit";

export type Booking = Record<string, string | number>;

interface Field {
  name: string;
  label: string;
  type: "number" | "select" | "boolean";
  group: string;
  default: string | number;
  min?: number;
  max?: number;
  options?: string[];
}

interface Schema {
  groups: string[];
  fields: Field[];
}

const inputClass =
  "w-full rounded-lg border border-line bg-white/5 px-3 py-2 text-sm outline-none transition focus:border-accent focus:ring-2 focus:ring-accent/30";

/** Form generated entirely from the backend schema, so field changes need no UI edits. */
export function BookingForm({ schemaPath, onChange, locked }: { schemaPath: string; onChange: (booking: Booking) => void; locked?: boolean }) {
  const schema = useApi<Schema>(schemaPath);
  const [values, setValues] = useState<Booking>({});

  const defaults = (fields: Field[]) => Object.fromEntries(fields.map((f) => [f.name, f.default]));

  useEffect(() => {
    if (schema.data) setValues(defaults(schema.data.fields));
  }, [schema.data]);

  useEffect(() => {
    if (Object.keys(values).length) onChange(values);
  }, [values]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!schema.data) return <Skeleton className="h-96" />;

  const set = (name: string, value: string | number) => setValues((v) => ({ ...v, [name]: value }));

  return (
    <Card>
      <CardTitle
        hint={
          <button onClick={() => setValues(defaults(schema.data.fields))} className="flex items-center gap-1 text-xs text-muted hover:text-fg">
            <RotateCcw className="h-3 w-3" /> Reset
          </button>
        }
      >
        Booking details
      </CardTitle>

      <div className={cx("space-y-6", locked && "pointer-events-none opacity-60")}>
        {schema.data.groups.map((group) => (
          <fieldset key={group}>
            <legend className="mb-3 text-xs font-semibold tracking-wider text-accent uppercase">{group}</legend>
            <div className="grid grid-cols-1 gap-x-4 gap-y-3 sm:grid-cols-2">
              {schema.data.fields
                .filter((f) => f.group === group)
                .map((field) => (
                  <label key={field.name} className="block text-xs text-muted">
                    {field.label}
                    <div className="mt-1.5">
                      {field.type === "select" && (
                        <select className={inputClass} value={values[field.name] ?? ""} onChange={(e) => set(field.name, e.target.value)}>
                          {field.options!.map((option) => (
                            <option key={option} value={option} className="bg-slate-900">{option}</option>
                          ))}
                        </select>
                      )}
                      {field.type === "number" && (
                        <div className="flex items-center gap-3">
                          <input
                            type="range"
                            min={field.min}
                            max={field.name === "LeadTime" ? 500 : field.min! > 100 ? field.max : Math.min(field.max!, 100)}
                            value={Number(values[field.name] ?? 0)}
                            onChange={(e) => set(field.name, Number(e.target.value))}
                            className="h-1 flex-1 cursor-pointer accent-[var(--accent)]"
                          />
                          <input
                            type="number"
                            min={field.min}
                            max={field.max}
                            value={values[field.name] ?? ""}
                            onChange={(e) => set(field.name, e.target.value === "" ? "" : Number(e.target.value))}
                            className={cx(inputClass, "w-20 text-center")}
                          />
                        </div>
                      )}
                      {field.type === "boolean" && (
                        <button
                          type="button"
                          role="switch"
                          aria-checked={values[field.name] === 1}
                          onClick={() => set(field.name, values[field.name] === 1 ? 0 : 1)}
                          className={cx("relative h-6 w-11 rounded-full transition", values[field.name] === 1 ? "bg-accent" : "bg-white/15")}
                        >
                          <span className={cx("absolute top-0.5 h-5 w-5 rounded-full bg-white transition-all", values[field.name] === 1 ? "left-5" : "left-0.5")} />
                        </button>
                      )}
                    </div>
                  </label>
                ))}
            </div>
          </fieldset>
        ))}
      </div>
    </Card>
  );
}
