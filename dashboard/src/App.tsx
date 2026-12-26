import { useEffect, useRef, useState, type SyntheticEvent } from "react"
import { Layers, RotateCcw, Video, VideoOff, X } from "lucide-react"
import { Bar, BarChart, CartesianGrid, Cell, LabelList, Pie, PieChart, XAxis, YAxis } from "recharts"

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart"

interface DayResponse {
  date: string
  totals: Record<string, number>
  total_s: number
  current: {
    id: number
    state: string
    start_ts: string
    duration_s: number
    source: string
  } | null
  preview_available?: boolean
}

interface TrendEntry {
  date: string
  totals: Record<string, number>
  total_s: number
}

interface TrendsResponse {
  days: number
  series: TrendEntry[]
}

const chartConfig = {
  active: { label: "Active", color: "var(--chart-1)" },
  idle: { label: "Idle", color: "var(--chart-2)" },
  away: { label: "Away", color: "var(--chart-3)" },
} satisfies ChartConfig

function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds || 0))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`
  if (m > 0) return `${m}m ${String(s).padStart(2, "0")}s`
  return `${s}s`
}

function formatCompact(seconds: number): string {
  if (!seconds || seconds <= 0) return ""
  if (seconds >= 3600) {
    const h = Math.floor(seconds / 3600)
    const m = Math.round((seconds % 3600) / 60)
    return m > 0 ? `${h}h ${m}m` : `${h}h`
  }
  if (seconds >= 60) return `${Math.round(seconds / 60)}m`
  return `${Math.round(seconds)}s`
}

function formatAxis(seconds: number): string {
  if (seconds === 0) return "0"
  if (seconds >= 3600) {
    const hrs = seconds / 3600
    return Number.isInteger(hrs) ? `${hrs}h` : `${hrs.toFixed(1)}h`
  }
  if (seconds >= 60) return `${Math.round(seconds / 60)}m`
  return `${Math.round(seconds)}s`
}

function formatDayTick(iso: string): string {
  const [y, m, d] = iso.split("-").map(Number)
  const dt = new Date(y, m - 1, d)
  return dt.toLocaleDateString([], { weekday: "short", day: "numeric" })
}

function formatTodayHeader(iso?: string): string {
  if (!iso) return ""
  const [y, m, d] = iso.split("-").map(Number)
  const dt = new Date(y, m - 1, d)
  return dt.toLocaleDateString([], { weekday: "long", month: "long", day: "numeric" })
}

function DurationParts({ seconds, loaded }: { seconds: number; loaded: boolean }) {
  if (!loaded) {
    return <span className="text-muted-foreground/50">—</span>
  }
  const total = Math.max(0, Math.round(seconds || 0))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60

  const parts: Array<{ value: string; unit: string }> =
    h > 0
      ? [
          { value: String(h), unit: "h" },
          { value: String(m).padStart(2, "0"), unit: "m" },
        ]
      : m > 0
        ? [
            { value: String(m), unit: "m" },
            { value: String(s).padStart(2, "0"), unit: "s" },
          ]
        : [{ value: String(s), unit: "s" }]

  return (
    <span className="inline-flex items-baseline gap-[0.18em] tabular-nums">
      {parts.map((part, idx) => (
        <span key={part.unit} className={idx > 0 ? "ml-[0.06em]" : undefined}>
          <span className="font-medium tracking-[-0.035em] text-foreground">{part.value}</span>
          <span className="ml-[0.06em] text-[0.44em] font-normal tracking-normal text-muted-foreground">
            {part.unit}
          </span>
        </span>
      ))}
    </span>
  )
}

const OVERLAY_STORAGE_KEY = "accountability.previewOverlays"

function MjpegStreamImage({
  src,
  alt,
  onLoad,
  onError,
  visible,
}: {
  src: string
  alt: string
  onLoad: (e: SyntheticEvent<HTMLImageElement>) => void
  onError: () => void
  visible: boolean
}) {
  const imgRef = useRef<HTMLImageElement | null>(null)

  useEffect(() => {
    const img = imgRef.current
    return () => {
      // Abort the MJPEG HTTP connection immediately when this image unmounts.
      if (img) {
        img.src = ""
      }
    }
  }, [])

  return (
    <img
      ref={imgRef}
      src={src}
      alt={alt}
      onLoad={onLoad}
      onError={onError}
      className={`h-full w-full object-contain transition-opacity duration-150 ${
        visible ? "opacity-100" : "opacity-0"
      }`}
    />
  )
}

function CameraPreviewCard({
  showOverlays,
  onToggleOverlays,
  onClose,
}: {
  showOverlays: boolean
  onToggleOverlays: () => void
  onClose: () => void
}) {
  const frameRef = useRef<HTMLDivElement | null>(null)
  const [retryToken, setRetryToken] = useState(0)
  const [loaded, setLoaded] = useState(false)
  const [errored, setErrored] = useState(false)
  const [aspectRatio, setAspectRatio] = useState(16 / 9)
  const [videoWidth, setVideoWidth] = useState<number | null>(null)

  const streamUrl = `/api/preview/stream?overlay=${showOverlays ? 1 : 0}&r=${retryToken}`

  useEffect(() => {
    setLoaded(false)
    setErrored(false)
  }, [streamUrl])

  useEffect(() => {
    const el = frameRef.current
    if (!el) return

    const update = () => {
      const h = el.getBoundingClientRect().height
      if (h > 0) {
        setVideoWidth(Math.round(h * aspectRatio))
      }
    }

    update()
    const observer = new ResizeObserver(update)
    observer.observe(el)
    return () => observer.disconnect()
  }, [aspectRatio])

  return (
    <Card
      role="region"
      aria-label="Live camera preview"
      className="h-full min-h-0 max-w-[50%] shrink-0 overflow-hidden"
    >
      <CardHeader className="shrink-0 items-center gap-3 px-4 pt-4 pb-2.5">
        <div className="flex items-center gap-2">
          <span
            className="h-2 w-2 rounded-full"
            style={{
              backgroundColor: errored
                ? "var(--destructive)"
                : loaded
                  ? "var(--chart-1)"
                  : "var(--muted-foreground)",
            }}
          />
          <CardTitle>Camera</CardTitle>
          <span className="text-xs text-muted-foreground tabular-nums">15 fps</span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleOverlays}
            aria-pressed={showOverlays}
            title={showOverlays ? "Hide zone & detection overlays" : "Show zone & detection overlays"}
            className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] transition-colors cursor-pointer ${
              showOverlays
                ? "bg-primary/15 text-primary ring-1 ring-primary/40"
                : "text-muted-foreground hover:bg-secondary hover:text-foreground"
            }`}
          >
            <Layers className="h-3 w-3" />
            Overlays
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close camera preview"
            title="Close camera preview"
            className="inline-flex h-6 w-6 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground cursor-pointer"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </CardHeader>

      <CardContent className="min-h-0 flex-1 px-4 pt-0 pb-4">
        <div
          ref={frameRef}
          style={{
            width: videoWidth ? `${videoWidth}px` : undefined,
            aspectRatio,
          }}
          className="relative h-full max-w-full overflow-hidden rounded-md bg-black"
        >
          <MjpegStreamImage
            key={streamUrl}
            src={streamUrl}
            alt={showOverlays ? "Live camera feed with detection overlays" : "Live camera feed"}
            onLoad={(e) => {
              const { naturalWidth, naturalHeight } = e.currentTarget
              if (naturalWidth > 0 && naturalHeight > 0) {
                setAspectRatio(naturalWidth / naturalHeight)
              }
              setLoaded(true)
              setErrored(false)
            }}
            onError={() => {
              setLoaded(false)
              setErrored(true)
            }}
            visible={loaded && !errored}
          />

          {!loaded && !errored && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-muted-foreground">
              Connecting…
            </div>
          )}

          {errored && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-xs text-muted-foreground">
              <span>Preview unavailable</span>
              <button
                type="button"
                onClick={() => setRetryToken((n) => n + 1)}
                className="inline-flex items-center gap-1.5 rounded border border-border bg-secondary px-2.5 py-1 text-[11px] text-foreground transition-colors hover:bg-muted cursor-pointer"
              >
                <RotateCcw className="h-3 w-3" />
                Retry
              </button>
            </div>
          )}
        </div>
      </CardContent>
    </Card>
  )
}

export default function App() {
  const [day, setDay] = useState<DayResponse | null>(null)
  const [trends, setTrends] = useState<TrendEntry[]>([])
  const [nowMs, setNowMs] = useState(() => Date.now())
  const [cameraOpen, setCameraOpen] = useState(false)
  const [showOverlays, setShowOverlays] = useState(() => {
    try {
      return window.localStorage.getItem(OVERLAY_STORAGE_KEY) === "1"
    } catch {
      return false
    }
  })

  const toggleOverlays = () => {
    setShowOverlays((prev) => {
      const next = !prev
      try {
        window.localStorage.setItem(OVERLAY_STORAGE_KEY, next ? "1" : "0")
      } catch {
        // Ignore storage restrictions.
      }
      return next
    })
  }

  useEffect(() => {
    const tick = window.setInterval(() => setNowMs(Date.now()), 1000)
    return () => window.clearInterval(tick)
  }, [])

  useEffect(() => {
    let cancelled = false

    async function load() {
      try {
        const [dayRes, trendRes] = await Promise.all([
          fetch("/api/day"),
          fetch("/api/trends?days=7"),
        ])
        if (!dayRes.ok || !trendRes.ok) return
        const dayJson: DayResponse = await dayRes.json()
        const trendJson: TrendsResponse = await trendRes.json()
        if (!cancelled) {
          setDay(dayJson)
          setTrends(trendJson.series)
        }
      } catch {
        // Retain last rendered snapshot during brief restarts.
      }
    }

    load()
    const timer = window.setInterval(load, 10000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [])

  const loaded = day !== null
  const activeS = day?.totals.active ?? 0
  const idleS = day?.totals.idle ?? 0
  const awayS = day?.totals.away ?? 0
  const totalS = activeS + idleS + awayS + (day?.totals.room_other ?? 0)

  const pieSum = activeS + idleS
  const activePct = pieSum > 0 ? (activeS / pieSum) * 100 : 0
  const idlePct = pieSum > 0 ? (idleS / pieSum) * 100 : 0

  const pieData =
    pieSum > 0
      ? [
          { name: "active", label: "Active", value: activeS, fill: "var(--chart-1)" },
          { name: "idle", label: "Idle", value: idleS, fill: "var(--chart-2)" },
        ].filter((d) => d.value > 0)
      : [{ name: "empty", label: "No data", value: 1, fill: "var(--muted)" }]

  const columnData = trends.map((entry) => {
    const active = entry.totals.active ?? 0
    const idle = entry.totals.idle ?? 0
    const away = entry.totals.away ?? 0
    const sum = active + idle + away
    const topKey = away > 0 ? "away" : idle > 0 ? "idle" : active > 0 ? "active" : null
    return {
      date: entry.date,
      label: formatDayTick(entry.date),
      active,
      idle,
      away,
      totalLabel: formatCompact(sum),
      topKey,
    }
  })

  const renderTopLabel = (barKey: "active" | "idle" | "away") => {
    return (props: { x?: string | number; y?: string | number; width?: string | number; index?: number }) => {
      const idx = props.index
      if (idx === undefined) return null
      const row = columnData[idx]
      if (!row || row.topKey !== barKey || !row.totalLabel) return null
      const x = Number(props.x ?? 0) + Number(props.width ?? 0) / 2
      const y = Number(props.y ?? 0) - 7
      return (
        <text
          x={x}
          y={y}
          textAnchor="middle"
          fill="#8e8e93"
          fontSize={11.5}
          fontWeight={500}
        >
          {row.totalLabel}
        </text>
      )
    }
  }

  const currentState = day?.current?.state ?? null
  const statusColor =
    currentState === "active"
      ? "var(--chart-1)"
      : currentState === "idle"
        ? "var(--chart-2)"
        : currentState === "away"
          ? "var(--chart-3)"
          : "transparent"
  const statusTitle = currentState
    ? currentState.charAt(0).toUpperCase() + currentState.slice(1)
    : "Stopped"

  const currentStartMs = day?.current?.start_ts ? Date.parse(day.current.start_ts) : NaN
  const currentElapsedS =
    currentState && Number.isFinite(currentStartMs)
      ? Math.max(0, (nowMs - currentStartMs) / 1000)
      : (day?.current?.duration_s ?? 0)

  return (
    <main className="mx-auto flex h-dvh w-screen max-w-[1360px] flex-col gap-3 overflow-hidden px-4 py-3.5 sm:gap-4 sm:px-7 sm:py-5">
      {/* Minimal editorial header */}
      <header className="flex shrink-0 items-baseline justify-between gap-4 border-b border-border pb-2.5">
        <div className="flex items-center gap-2.5">
          <h1 className="text-[15px] font-semibold tracking-[-0.015em] text-foreground">
            Accountability
          </h1>
          <span
            className="h-2.5 w-2.5 rounded-full border"
            style={{
              backgroundColor: statusColor,
              borderColor: currentState ? "transparent" : "var(--chart-3)",
            }}
            title={statusTitle}
            aria-label={`Status: ${statusTitle}`}
          />
          {currentState && (
            <span className="text-xs text-muted-foreground tabular-nums">
              {formatDuration(currentElapsedS)}
            </span>
          )}
        </div>
        <div className="flex items-center gap-3">
          {day?.preview_available && (
            <button
              type="button"
              onClick={() => setCameraOpen((open) => !open)}
              aria-pressed={cameraOpen}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                cameraOpen
                  ? "border-primary/40 bg-primary/15 text-primary"
                  : "border-border bg-secondary/60 text-muted-foreground hover:bg-secondary hover:text-foreground"
              }`}
            >
              {cameraOpen ? <VideoOff className="h-3 w-3" /> : <Video className="h-3 w-3" />}
              Camera
            </button>
          )}
          <span className="text-xs text-muted-foreground tabular-nums">
            {formatTodayHeader(day?.date)}
          </span>
        </div>
      </header>

      {/* Top band: 7-day stacked column chart (+ collapsible camera preview) */}
      <div className="flex min-h-0 flex-[1.15] gap-3 sm:gap-4">
      <Card className="h-full min-h-0 min-w-0 flex-1">
        <CardHeader className="shrink-0">
          <div className="flex items-baseline gap-2.5">
            <CardTitle>Last 7 days</CardTitle>
            <span className="text-xs text-muted-foreground">Daily breakdown</span>
          </div>
          <div className="flex items-center gap-4 text-xs text-muted-foreground">
            {(["active", "idle", "away"] as const).map((key) => (
              <span key={key} className="inline-flex items-center gap-1.5">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: chartConfig[key].color }}
                />
                {chartConfig[key].label}
              </span>
            ))}
          </div>
        </CardHeader>
        <CardContent className="min-h-0 flex-1 pt-2 pb-3">
          <ChartContainer config={chartConfig} className="aspect-auto h-full w-full">
            <BarChart data={columnData} margin={{ top: 20, right: 8, left: -4, bottom: 2 }}>
              <CartesianGrid vertical={false} stroke="#232327" />
              <XAxis
                dataKey="label"
                tickLine={false}
                axisLine={{ stroke: "#26262a" }}
                tickMargin={8}
                tick={{ fill: "#8e8e93", fontSize: 12 }}
              />
              <YAxis
                tickLine={false}
                axisLine={false}
                width={44}
                tickFormatter={formatAxis}
                tick={{ fill: "#71717a", fontSize: 11.5 }}
              />
              <ChartTooltip
                cursor={{ fill: "rgba(255, 255, 255, 0.04)" }}
                content={
                  <ChartTooltipContent
                    valueFormatter={formatDuration}
                    labelFormatter={(lbl) => String(lbl)}
                  />
                }
              />
              <Bar dataKey="active" stackId="day" fill="var(--chart-1)" maxBarSize={68} isAnimationActive={false}>
                <LabelList content={renderTopLabel("active")} />
              </Bar>
              <Bar dataKey="idle" stackId="day" fill="var(--chart-2)" maxBarSize={68} isAnimationActive={false}>
                <LabelList content={renderTopLabel("idle")} />
              </Bar>
              <Bar
                dataKey="away"
                stackId="day"
                fill="var(--chart-3)"
                radius={[2, 2, 0, 0]}
                maxBarSize={68}
                isAnimationActive={false}
              >
                <LabelList content={renderTopLabel("away")} />
              </Bar>
            </BarChart>
          </ChartContainer>
        </CardContent>
      </Card>

      {cameraOpen && day?.preview_available && (
        <CameraPreviewCard
          showOverlays={showOverlays}
          onToggleOverlays={toggleOverlays}
          onClose={() => setCameraOpen(false)}
        />
      )}
      </div>

      {/* Bottom band: Pie (left) + Unified 2x2 BAN sheet (right) */}
      <div className="grid min-h-0 flex-1 grid-cols-2 gap-3 sm:gap-4">
        {/* Bottom-left: Active vs Idle pie chart */}
        <Card className="h-full min-h-0">
          <CardHeader className="shrink-0">
            <CardTitle>Active vs Idle</CardTitle>
            <span className="text-xs text-muted-foreground">Today</span>
          </CardHeader>
          <CardContent className="flex min-h-0 flex-1 items-center justify-center gap-5 pt-0 sm:gap-10">
            <div className="h-full min-h-0 w-[52%] max-w-[290px]">
              <ChartContainer config={chartConfig} className="aspect-auto h-full w-full">
                <PieChart>
                  {pieSum > 0 && (
                    <ChartTooltip
                      content={
                        <ChartTooltipContent
                          valueFormatter={(val) => {
                            const pct = pieSum > 0 ? (val / pieSum) * 100 : 0
                            return `${formatDuration(val)} · ${pct.toFixed(1)}%`
                          }}
                        />
                      }
                    />
                  )}
                  <Pie
                    data={pieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    outerRadius="88%"
                    startAngle={90}
                    endAngle={-270}
                    stroke="#161618"
                    strokeWidth={pieData.length > 1 ? 2 : 0}
                    isAnimationActive={false}
                  >
                    {pieData.map((entry) => (
                      <Cell key={entry.name} fill={entry.fill} />
                    ))}
                  </Pie>
                </PieChart>
              </ChartContainer>
            </div>

            <div className="flex min-w-[116px] shrink-0 flex-col justify-center">
              <div className="pb-3.5 sm:pb-4">
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                  <span className="h-2 w-2 rounded-full" style={{ backgroundColor: "var(--chart-1)" }} />
                  Active
                </div>
                <div className="mt-1 font-medium tracking-[-0.03em] text-foreground tabular-nums text-[clamp(1.25rem,min(2.6vw,3.8vh),2.1rem)] leading-none">
                  {activePct.toFixed(1)}
                  <span className="ml-0.5 text-[0.55em] font-normal text-muted-foreground">%</span>
                </div>
                <div className="mt-1 text-xs text-muted-foreground tabular-nums">
                  {formatDuration(activeS)}
                </div>
              </div>

              <div className="border-t border-border pt-3.5 sm:pt-4">
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                  <span className="h-2 w-2 rounded-full" style={{ backgroundColor: "var(--chart-2)" }} />
                  Idle
                </div>
                <div className="mt-1 font-medium tracking-[-0.03em] text-foreground tabular-nums text-[clamp(1.25rem,min(2.6vw,3.8vh),2.1rem)] leading-none">
                  {idlePct.toFixed(1)}
                  <span className="ml-0.5 text-[0.55em] font-normal text-muted-foreground">%</span>
                </div>
                <div className="mt-1 text-xs text-muted-foreground tabular-nums">
                  {formatDuration(idleS)}
                </div>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Bottom-right: Unified hairline-divided 2x2 BAN grid */}
        <Card className="grid h-full min-h-0 grid-cols-2 grid-rows-2 overflow-hidden p-0">
          <div className="flex flex-col justify-between border-r border-b border-border p-4 sm:p-6">
            <span className="text-xs text-muted-foreground">Total tracked</span>
            <div className="text-[clamp(1.5rem,min(3.5vw,5.4vh),3.1rem)] leading-none">
              <DurationParts seconds={totalS} loaded={loaded} />
            </div>
          </div>

          <div className="flex flex-col justify-between border-b border-border p-4 sm:p-6">
            <span className="inline-flex items-center gap-2 text-xs text-muted-foreground">
              <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: "var(--chart-1)" }} />
              Active
            </span>
            <div className="text-[clamp(1.5rem,min(3.5vw,5.4vh),3.1rem)] leading-none">
              <DurationParts seconds={activeS} loaded={loaded} />
            </div>
          </div>

          <div className="flex flex-col justify-between border-r border-border p-4 sm:p-6">
            <span className="inline-flex items-center gap-2 text-xs text-muted-foreground">
              <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: "var(--chart-2)" }} />
              Idle
            </span>
            <div className="text-[clamp(1.5rem,min(3.5vw,5.4vh),3.1rem)] leading-none">
              <DurationParts seconds={idleS} loaded={loaded} />
            </div>
          </div>

          <div className="flex flex-col justify-between p-4 sm:p-6">
            <span className="inline-flex items-center gap-2 text-xs text-muted-foreground">
              <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: "var(--chart-3)" }} />
              Away
            </span>
            <div className="text-[clamp(1.5rem,min(3.5vw,5.4vh),3.1rem)] leading-none">
              <DurationParts seconds={awayS} loaded={loaded} />
            </div>
          </div>
        </Card>
      </div>
    </main>
  )
}
