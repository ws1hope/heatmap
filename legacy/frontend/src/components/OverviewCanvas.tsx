import { useEffect, useMemo, useRef, useState } from 'react'
import { Group, Layer, Stage, Text } from 'react-konva'
import Konva from 'konva'
import { useStore } from '../store'
import CamSubplotNode from './CamSubplotNode'

interface Props {
  width: number
  height: number
}

/**
 * AI-CAM overview canvas.
 *
 * Layout:
 *   Stage (full panel)
 *     └── Layer
 *         └── Group "overview"   ← draggable + scalable as a unit
 *             ├── Optional title
 *             └── Grid of CamSubplotNode
 *
 * The Group is what you drag/zoom; the Stage is just the viewport.
 * Exporting calls overview.toDataURL() so the saved PNG has no checker
 * background — exactly the figure you composed.
 */
export default function OverviewCanvas({ width, height }: Props) {
  const results = useStore((s) => s.overviewResults)
  const label = useStore((s) => s.overviewLabel)
  const tc = useStore((s) => s.overviewTargetClass)
  const grid = useStore((s) => s.grid)

  const stageRef = useRef<Konva.Stage>(null)
  const overviewRef = useRef<Konva.Group>(null)
  const [scale, setScale] = useState(1)
  const [pos, setPos] = useState({ x: 0, y: 0 })

  // Recompute layout when grid config or results change.
  const layout = useMemo(() => {
    const cols = Math.max(1, grid.columns)
    const cellW = grid.cellSize
    const cellH = grid.cellSize + (grid.showTitle ? grid.titleHeight : 0)
    const rows = Math.ceil(results.length / cols)
    const headerH = 36
    const totalW = cols * cellW + (cols - 1) * grid.colGap
    const totalH = headerH + rows * cellH + (rows - 1) * grid.rowGap
    const cells = results.map((r, i) => {
      const col = i % cols
      const row = Math.floor(i / cols)
      return {
        r,
        x: col * (cellW + grid.colGap),
        y: headerH + row * (cellH + grid.rowGap),
        w: cellW,
        h: cellH,
      }
    })
    return { cells, totalW, totalH, headerH }
  }, [results, grid])

  // Center the overview when its size or the stage size changes.
  useEffect(() => {
    setPos({
      x: Math.max(20, (width - layout.totalW * scale) / 2),
      y: Math.max(20, (height - layout.totalH * scale) / 2),
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layout.totalW, layout.totalH, width, height])

  const onWheel = (e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault()
    const stage = stageRef.current
    const group = overviewRef.current
    if (!stage || !group) return
    const oldScale = group.scaleX() || 1
    const pointer = stage.getPointerPosition()
    if (!pointer) return
    const mousePointTo = {
      x: (pointer.x - group.x()) / oldScale,
      y: (pointer.y - group.y()) / oldScale,
    }
    const direction = e.evt.deltaY > 0 ? -1 : 1
    const factor = 1.08
    const newScale = Math.min(8, Math.max(0.15, direction > 0 ? oldScale * factor : oldScale / factor))
    setScale(newScale)
    setPos({
      x: pointer.x - mousePointTo.x * newScale,
      y: pointer.y - mousePointTo.y * newScale,
    })
  }

  // Hand the export function to the toolbar via a module-level event bus.
  useEffect(() => {
    ;(window as any).__exportOverview = (pixelRatio = 2) => {
      const group = overviewRef.current
      if (!group) return null
      // Save current transform, snap to (0,0, scale=1) for clean export, restore.
      const oldX = group.x(), oldY = group.y(), oldS = group.scaleX()
      group.position({ x: 0, y: 0 })
      group.scale({ x: 1, y: 1 })
      const rect = group.getClientRect({ relativeTo: stageRef.current as any })
      const url = group.toDataURL({
        x: rect.x,
        y: rect.y,
        width: rect.width,
        height: rect.height,
        pixelRatio,
        mimeType: 'image/png',
      })
      group.position({ x: oldX, y: oldY })
      group.scale({ x: oldS, y: oldS })
      return url
    }
  }, [])

  if (results.length === 0) {
    return (
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          height: '100%',
          color: 'var(--muted)',
          fontSize: 14,
        }}
      >
        请在左侧上传图片、选择模型与方法,然后点击「生成总览」。
      </div>
    )
  }

  return (
    <Stage width={width} height={height} ref={stageRef} onWheel={onWheel}>
      <Layer>
        <Group
          ref={overviewRef}
          x={pos.x}
          y={pos.y}
          scaleX={scale}
          scaleY={scale}
          draggable
          onDragEnd={(e) => setPos({ x: e.target.x(), y: e.target.y() })}
        >
          <Text
            text={`AI-CAM Overview · target: ${label} (#${tc ?? '?'})`}
            x={0}
            y={4}
            fontSize={16}
            fontStyle="700"
            fontFamily="-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif"
            fill="#1f2328"
          />
          {layout.cells.map((c, i) => (
            <CamSubplotNode
              key={`${c.r.method}-${i}`}
              result={c.r}
              x={c.x}
              y={c.y}
              width={c.w}
              height={c.h}
              titleHeight={grid.titleHeight}
              titleFontSize={grid.titleFontSize}
              titleColor={grid.titleColor}
              showTitle={grid.showTitle}
            />
          ))}
        </Group>
      </Layer>
    </Stage>
  )
}
