import { BarChart, GaugeChart, LineChart, PieChart, ScatterChart } from "echarts/charts";
import { GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useEffect, useRef } from "react";

import { useTheme } from "../core/theme";

echarts.use([LineChart, BarChart, PieChart, ScatterChart, GaugeChart, GridComponent, TooltipComponent, LegendComponent, MarkLineComponent, CanvasRenderer]);

export const palette = ["#8b5cf6", "#22d3ee", "#f59e0b", "#10b981", "#f43f5e", "#38bdf8"];

export function useChartTheme() {
  const { theme } = useTheme();
  const dark = theme === "dark";
  return {
    palette,
    text: dark ? "#8f93b5" : "#62668a",
    grid: dark ? "rgba(255,255,255,0.07)" : "rgba(20,20,60,0.08)",
    tooltip: {
      backgroundColor: dark ? "rgba(14,14,28,0.92)" : "rgba(255,255,255,0.95)",
      borderColor: dark ? "rgba(255,255,255,0.1)" : "rgba(20,20,60,0.1)",
      textStyle: { color: dark ? "#eef0ff" : "#14142b" },
    },
  };
}

export function Chart({ option, height = 280 }: { option: echarts.EChartsCoreOption; height?: number }) {
  const element = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const instance = echarts.init(element.current!);
    chart.current = instance;
    const observer = new ResizeObserver(() => instance.resize());
    observer.observe(element.current!);
    return () => {
      observer.disconnect();
      instance.dispose();
    };
  }, []);

  useEffect(() => {
    chart.current?.setOption({ backgroundColor: "transparent", animationDuration: 900, ...option }, true);
  }, [option]);

  return <div ref={element} style={{ height }} className="w-full" />;
}
