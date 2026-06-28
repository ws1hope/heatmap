import { useStore } from '../store'

export default function GridControls() {
  const grid = useStore((s) => s.grid)
  const setGrid = useStore((s) => s.setGrid)

  const exportPng = () => {
    const fn = (window as any).__exportOverview
    if (!fn) return
    const url = fn(2)
    if (!url) return
    const a = document.createElement('a')
    a.href = url
    a.download = `ai-cam-overview-${Date.now()}.png`
    document.body.appendChild(a)
    a.click()
    a.remove()
  }

  return (
    <div className="canvas-toolbar">
      <div style={{ fontWeight: 600, fontSize: 12, color: 'var(--muted)' }}>布局</div>
      <div className="row">
        <span className="label">列数</span>
        <input
          type="number"
          min={1}
          max={12}
          value={grid.columns}
          onChange={(e) => setGrid({ columns: Math.max(1, Number(e.target.value) || 1) })}
        />
      </div>
      <div className="row">
        <span className="label">子图边长</span>
        <input
          type="number"
          min={80}
          max={600}
          step={10}
          value={grid.cellSize}
          onChange={(e) => setGrid({ cellSize: Math.max(80, Number(e.target.value) || 220) })}
        />
      </div>
      <div className="row">
        <span className="label">行间距</span>
        <input
          type="number"
          min={0}
          value={grid.rowGap}
          onChange={(e) => setGrid({ rowGap: Math.max(0, Number(e.target.value) || 0) })}
        />
        <span className="label">列间距</span>
        <input
          type="number"
          min={0}
          value={grid.colGap}
          onChange={(e) => setGrid({ colGap: Math.max(0, Number(e.target.value) || 0) })}
        />
      </div>

      <div style={{ fontWeight: 600, fontSize: 12, color: 'var(--muted)', marginTop: 8 }}>标题</div>
      <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
        <input
          type="checkbox"
          checked={grid.showTitle}
          onChange={(e) => setGrid({ showTitle: e.target.checked })}
        />
        显示方法名标题
      </label>
      <div className="row">
        <span className="label">字号</span>
        <input
          type="number"
          min={8}
          max={48}
          value={grid.titleFontSize}
          onChange={(e) => setGrid({ titleFontSize: Math.max(8, Number(e.target.value) || 16) })}
        />
        <span className="label">颜色</span>
        <input
          type="color"
          value={grid.titleColor}
          onChange={(e) => setGrid({ titleColor: e.target.value })}
          style={{ width: 32, height: 28, padding: 0 }}
        />
      </div>

      <button className="primary" onClick={exportPng} style={{ marginTop: 8 }}>
        📷 导出 PNG
      </button>
      <div style={{ fontSize: 11, color: 'var(--muted)' }}>
        滚轮: 缩放 · 拖拽: 移动总览
      </div>
    </div>
  )
}
