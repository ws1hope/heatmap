import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api } from '../api/client'
import CatalogLoader from '../components/CatalogLoader'
import GridControls from '../components/GridControls'
import ImageUploader from '../components/ImageUploader'
import MethodSelector from '../components/MethodSelector'
import ModelPicker from '../components/ModelPicker'
import OverviewCanvas from '../components/OverviewCanvas'
import TargetLayerPicker from '../components/TargetLayerPicker'
import { useStore } from '../store'

export default function OverviewPage() {
  const image = useStore((s) => s.image)
  const modelId = useStore((s) => s.modelId)
  const selected = useStore((s) => s.selectedMethods)
  const refine = useStore((s) => s.refine)
  const targetLayer = useStore((s) => s.targetLayer)
  const targetClass = useStore((s) => s.targetClass)
  const setOverview = useStore((s) => s.setOverview)
  const results = useStore((s) => s.overviewResults)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const canvasRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 800, h: 600 })

  useLayoutEffect(() => {
    const el = canvasRef.current
    if (!el) return
    const update = () => setSize({ w: el.clientWidth, h: el.clientHeight })
    update()
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    document.title = 'AI-CAM 总览 · Grad-CAM Studio'
  }, [])

  const run = async () => {
    if (!image || !modelId || selected.length === 0) return
    setRunning(true)
    setError(null)
    try {
      const resp = await api.camOverview({
        image_id: image.id,
        model_id: modelId,
        methods: selected,
        target_class: targetClass,
        target_layer: targetLayer,
        refine,
      })
      setOverview(resp.results, resp.label, resp.target_class)
    } catch (e: any) {
      setError(e?.response?.data?.detail ?? e?.message ?? 'request failed')
    } finally {
      setRunning(false)
    }
  }

  const okCount = results.filter((r) => r.status === 'ok').length
  const errCount = results.filter((r) => r.status === 'error').length

  return (
    <div className="layout">
      <CatalogLoader />
      <aside className="sidebar">
        <div className="group">
          <h3>图片</h3>
          <ImageUploader />
        </div>
        <div className="group">
          <h3>模型</h3>
          <ModelPicker />
        </div>
        <div className="group">
          <h3>Target Layer (可选覆盖)</h3>
          <TargetLayerPicker />
        </div>
        <div className="group">
          <h3>目标类别 (可选)</h3>
          <input
            type="number"
            placeholder="留空 = 模型预测"
            value={targetClass ?? ''}
            onChange={(e) => {
              const v = e.target.value
              useStore.getState().setTargetClass(v === '' ? null : Number(v))
            }}
            style={{ width: '100%' }}
          />
        </div>
        <div className="group">
          <h3>CAM 方法</h3>
          <MethodSelector mode="multi" />
        </div>
        <button
          className="primary"
          onClick={run}
          disabled={!image || !modelId || selected.length === 0 || running}
          style={{ width: '100%' }}
        >
          {running ? <><span className="spinner" /> &nbsp;计算中…</> : `生成总览 (${selected.length} 种)`}
        </button>
        {error && <div className="error" style={{ marginTop: 8 }}>{error}</div>}
      </aside>
      <main className="main">
        <div className="canvas-wrap" ref={canvasRef}>
          <OverviewCanvas width={size.w} height={size.h} />
          {results.length > 0 && <GridControls />}
        </div>
        <div className="status-bar">
          <span>
            {results.length > 0
              ? `共 ${results.length} 个方法 · 成功 ${okCount} · 失败 ${errCount}`
              : '尚未生成'}
          </span>
          <span>滚轮缩放 · 拖拽移动 · 导出按钮在右上角</span>
        </div>
      </main>
    </div>
  )
}
