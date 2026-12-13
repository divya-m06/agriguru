import { FlaskConical, LucideIcon, ScanEye, Sprout, TrendingUp } from "lucide-react";
import type { ModelKey } from "../api/types";

export const APP_NAME = "Smart Farming Assistant";

export interface Tool {
  key: ModelKey;
  path: string;
  label: string;
  icon: LucideIcon;
  color: string;
}

/** The four tools. Every page, menu and history row takes its name, icon and colour from here. */
export const TOOLS: Tool[] = [
  { key: "crop_recommendation", path: "/crop", label: "Crop recommendation", icon: Sprout, color: "var(--tool-crop)" },
  { key: "disease_detection", path: "/disease", label: "Disease detection", icon: ScanEye, color: "var(--tool-disease)" },
  { key: "yield_prediction", path: "/yield", label: "Yield forecast", icon: TrendingUp, color: "var(--tool-yield)" },
  { key: "fertilizer_recommendation", path: "/fertilizer", label: "Fertilizer recommendation", icon: FlaskConical, color: "var(--tool-fertilizer)" },
];

export const toolFor = (model: string): Tool | undefined => TOOLS.find((t) => t.key === model);
