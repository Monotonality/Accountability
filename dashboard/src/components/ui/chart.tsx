import * as React from "react"
import * as RechartsPrimitive from "recharts"

import { cn } from "@/lib/utils"

export type ChartConfig = {
  [k in string]: {
    label?: React.ReactNode
    color?: string
  }
}

type ChartContextProps = {
  config: ChartConfig
}

const ChartContext = React.createContext<ChartContextProps | null>(null)

function useChart() {
  const context = React.useContext(ChartContext)
  if (!context) {
    throw new Error("useChart must be used within a <ChartContainer />")
  }
  return context
}

function ChartContainer({
  id,
  className,
  children,
  config,
  ...props
}: React.ComponentProps<"div"> & {
  config: ChartConfig
  children: React.ComponentProps<typeof RechartsPrimitive.ResponsiveContainer>["children"]
}) {
  const uniqueId = React.useId()
  const chartId = `chart-${id || uniqueId.replace(/:/g, "")}`

  return (
    <ChartContext.Provider value={{ config }}>
      <div
        data-slot="chart"
        data-chart={chartId}
        className={cn(
          "[&_.recharts-cartesian-axis-tick_text]:fill-muted-foreground [&_.recharts-cartesian-grid_line]:stroke-border/60 flex justify-center text-xs [&_.recharts-layer]:outline-none [&_.recharts-surface]:outline-none",
          className
        )}
        {...props}
      >
        <ChartStyle id={chartId} config={config} />
        <RechartsPrimitive.ResponsiveContainer width="100%" height="100%">
          {children}
        </RechartsPrimitive.ResponsiveContainer>
      </div>
    </ChartContext.Provider>
  )
}

const ChartStyle = ({ id, config }: { id: string; config: ChartConfig }) => {
  const colorEntries = Object.entries(config).filter(([, cfg]) => cfg.color)
  if (!colorEntries.length) return null

  const css = `
[data-chart=${id}] {
${colorEntries.map(([key, cfg]) => `  --color-${key}: ${cfg.color};`).join("\n")}
}`
  return <style dangerouslySetInnerHTML={{ __html: css }} />
}

const ChartTooltip = RechartsPrimitive.Tooltip

type TooltipPayloadItem = {
  name?: string
  dataKey?: string | number
  value?: number
  color?: string
  payload?: Record<string, unknown>
}

function ChartTooltipContent({
  active,
  payload,
  label,
  valueFormatter,
  labelFormatter,
}: {
  active?: boolean
  payload?: TooltipPayloadItem[]
  label?: string
  valueFormatter?: (value: number) => string
  labelFormatter?: (label: string) => string
}) {
  const { config } = useChart()
  if (!active || !payload?.length) return null

  const fmt = valueFormatter ?? ((v: number) => String(v))
  const header = label ? (labelFormatter ? labelFormatter(label) : label) : null

  return (
    <div className="bg-popover text-popover-foreground grid min-w-[9.5rem] gap-1.5 rounded-md px-3 py-2 text-xs shadow-md">
      {header && <div className="font-medium text-popover-foreground/90">{header}</div>}
      <div className="grid gap-1">
        {payload.map((item, idx) => {
          const key = String(item.dataKey ?? item.name ?? idx)
          const cfg = config[key]
          const color = cfg?.color ?? item.color ?? "var(--chart-1)"
          const val = Number(item.value ?? 0)
          return (
            <div key={key} className="flex items-center justify-between gap-5 tabular-nums">
              <div className="flex items-center gap-2 text-popover-foreground/70">
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{ backgroundColor: color }}
                />
                <span>{cfg?.label ?? item.name ?? key}</span>
              </div>
              <span className="font-medium text-popover-foreground">{fmt(val)}</span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export { ChartContainer, ChartTooltip, ChartTooltipContent }
