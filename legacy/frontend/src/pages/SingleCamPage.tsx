import { useEffect, useState } from 'react'
import { api, type CamSingleResponse } from '../api/client'
import CatalogLoader from '../components/CatalogLoader'
import ImageUploader from '../components/ImageUploader'
import MethodSelector from '../components/MethodSelector'
import ModelPicker from '../components/ModelPicker'
import TargetLayerPicker from '../components/TargetLayerPicker'
import { useStore } from '../store'

export default function SingleCamPage() {
  const image = useStore((s) => s.image)
  const modelId = useStore((s) => s.modelId)
  const refine = useStore((s) => s.refine)
  const targetLayer = useStore((s) => s.targetLayer)
  const targetClass = useStore((s) => s.targetClass)
  const [method, setMethod] = useState<string>('gradcam')
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<CamSingleResponse | null>(null)
  const [imageWeight, setImageWeight] = useState(0.5)

  useEffect(() => {
    document.title = '单方法 · Grad-CAM Studio'
  }, [])

  const run = async () => {
    if (!image || !modelId || !method) return
    setRunning(true)
    setError(null)
    try {
      const resp = await api.camSingle({
        image_id: image.id,
        model_id: modelId,
        method,
        target_class: targetClass,
        target_layer: targetLayer,
        refine,
        image_weight: imageWeight,
      })
      setResult(resp)
    } catch (e: any) {
      setError(e?.response?.data?.detail ?? e?.message ?? 'request failed')
    } finally {
      setRunning(false)
    }
  }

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
          <h3>CAM 方法</h3>
          <MethodSelector mode="single" singleSelected={method} onSingleChange={setMethod} />
        </div>
        <div className="group">
          <h3>Target Layer (可选)</h3>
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
          <h3>叠加权重 ({imageWeight.toFixed(2)})</h3>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={imageWeight}
            onChange={(e) => setImageWeight(Number(e.target.value))}
            style={{ width: '100%' }}
          />
        </div>
        <button
          className="primary"
          onClick={run}
          disabled={!image || !modelId || !method || running}
          style={{ width: '100%' }}
        >
          {running ? <><span className="spinner" /> &nbsp;计算中…</> : '生成热力图'}
        </button>
        {error && <div className="error" style={{ marginTop: 8 }}>{error}</div>}
      </aside>
      <main className="main" style={{ padding: 24, overflowY: 'auto' }}>
        {!result ? (
          <div style={{ color: 'var(--muted)' }}>
            上传图片 → 选模型 → 选方法 → 生成。第一次切换模型会下载/加载权重,请稍候。
          </div>
        ) : (
          <div style={{ display: 'flex', gap: 24, flexWrap: 'wrap' }}>
            <figure style={{ margin: 0 }}>
              <figcaption style={{ fontWeight: 600, marginBottom: 8 }}>原图</figcaption>
              {image && <img src={image.url} style={{ maxWidth: 360, borderRadius: 8 }} />}
            </figure>
            <figure style={{ margin: 0 }}>
              <figcaption style={{ fontWeight: 600, marginBottom: 8 }}>
                {result.method} · {result.time_ms} ms
              </figcaption>
              <img src={result.overlay_url} style={{ maxWidth: 360, borderRadius: 8 }} />
            </figure>
            <figure style={{ margin: 0 }}>
              <figcaption style={{ fontWeight: 600, marginBottom: 8 }}>灰度热力图</figcaption>
              <img src={result.heatmap_url} style={{ maxWidth: 360, borderRadius: 8 }} />
            </figure>
            <div style={{ width: '100%' }}>
              <h3 style={{ marginBottom: 8 }}>Top-5 预测</h3>
              <table style={{ borderCollapse: 'collapse', fontSize: 14 }}>
                <thead>
                  <tr>
                    <th style={{ textAlign: 'left', padding: '4px 12px' }}>#</th>
                    <th style={{ textAlign: 'left', padding: '4px 12px' }}>类别</th>
                    <th style={{ textAlign: 'left', padding: '4px 12px' }}>类索引</th>
                    <th style={{ textAlign: 'left', padding: '4px 12px' }}>概率</th>
                  </tr>
                </thead>
                <tbody>
                  {result.top5.map((p, i) => (
                    <tr
                      key={i}
                      style={{
                        background: p.class_idx === result.target_class ? '#dbeafe' : 'transparent',
                      }}
                    >
                      <td style={{ padding: '4px 12px' }}>{i + 1}</td>
                      <td style={{ padding: '4px 12px' }}>{p.label}</td>
                      <td style={{ padding: '4px 12px' }}>{p.class_idx}</td>
                      <td style={{ padding: '4px 12px' }}>{(p.score * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div style={{ marginTop: 12, fontSize: 13, color: 'var(--muted)' }}>
                解释目标: <strong>{result.target_class}</strong>{' '}
                {result.target_class === result.top5[0].class_idx && '(模型预测最高类)'}
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  )
}
