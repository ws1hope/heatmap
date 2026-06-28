import { useStore } from '../store'

/** Optional override for target_layer (a dotted path inside the model). */
export default function TargetLayerPicker() {
  const layer = useStore((s) => s.targetLayer)
  const setLayer = useStore((s) => s.setTargetLayer)
  const models = useStore((s) => s.models)
  const modelId = useStore((s) => s.modelId)
  const preset = models.find((m) => m.id === modelId)

  return (
    <div>
      <input
        type="text"
        placeholder={preset?.default_target_layer ?? '默认'}
        value={layer ?? ''}
        onChange={(e) => setLayer(e.target.value || null)}
        style={{ width: '100%' }}
      />
      <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 4 }}>
        留空使用默认: <code>{preset?.default_target_layer}</code>
      </div>
    </div>
  )
}
