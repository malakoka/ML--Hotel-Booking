export interface Dataset {
  available: boolean;
  reason?: string;
  rows: number;
  columns: { name: string; kind: "number" | "text"; missing: number; unique: number }[];
  source_url: string;
  article_url: string;
  source_verified: boolean;
  cancel_rate: number;
  adr: { mean: number; median: number; min: number; max: number };
  period: { from: string; to: string };
  split: { rows: Record<"train" | "validation" | "test", number>; groups: Record<"train" | "validation" | "test", number>; seed: number } | null;
  monthly: { month: string; bookings: number; cancel_rate: number; adr: number }[];
  segments: { name: string; bookings: number }[];
}
