import { useStore } from '../store'

interface Props {
  mode: 'single' | 'multi'
  singleSelected?: string
  onSingleChange?: (key: string) => void
}

export default function MethodSelector({ mode, singleSelected, onSingleChange }: Props) {
  const methods = useStore((s) => s.methods)
  const selectedMethods = useStore((s) => s.selectedMethods)
  const toggle = useStore((s) => s.toggleMethod)
  const setAll = useStore((s) => s.setSelectedMethods)
  const refine = useStore((s) => s.refine)
  const setRefine = useStore((s) => s.setRefine)
  const models = useStore((s) => s.models)
  const modelId = useStore((s) => s.modelId)

  const currentModel = models.find((m) => m.id === modelId)
  const gradOk = currentModel?.supports_gradients ?? true
  const hasRefine = methods.some((m) => m.key === 'refinecam')

  // Filter out meta methods from the selectable grid — they go through the
  // "Refine" toggle below.
  const selectable = methods.filter((m) => !m.is_meta)

  if (mode === 'single') {
    return (
      <div>
        <select
          value={singleSelected ?? ''}
          onChange={(e) => onSingleChange?.(e.target.value)}
          style={{ width: '100%' }}
        >
          {selectable.map((m) => {
            const disabled = m.requires_grad && !gradOk
            return (
              <option key={m.key} value={m.key} disabled={disabled}>
                {m.display_name}
                {disabled ? ' (需要梯度)' : ''}
              </option>
            )
          })}
        </select>
        {hasRefine && (
          <label style={{ display: 'flex', gap: 6, marginTop: 8, fontSize: 13 }}>
            <input type="checkbox" checked={refine} onChange={(e) => setRefine(e.target.checked)} />
            用 RefineCAM 跨多层聚合
          </label>
        )}
      </div>
    )
  }

  return (
    <div>
      <div style={{ marginBottom: 6, display: 'flex', gap: 4 }}>
        <button onClick={() => setAll(selectable.map((m) => m.key))} style={{ fontSize: 12 }}>
          全选
        </button>
        <button onClick={() => setAll([])} style={{ fontSize: 12 }}>
          清空
        </button>
        <button
          onClick={() =>
            setAll(
              selectable
                .filter((m) => !m.requires_grad || gradOk)
                .filter((m) => m.key !== 'segeigencam' && m.key !== 'randomcam')
                .map((m) => m.key),
            )
          }
          style={{ fontSize: 12 }}
        >
          推荐
        </button>
      </div>
      <div className="method-grid">
        {selectable.map((m) => {
          const disabled = m.requires_grad && !gradOk
          const checked = selectedMethods.includes(m.key)
          return (
            <label
              key={m.key}
              className={disabled ? 'disabled' : ''}
              title={m.notes ?? m.display_name}
            >
              <input
                type="checkbox"
                checked={checked}
                disabled={disabled}
                onChange={() => toggle(m.key)}
              />
              {m.display_name}
            </label>
          )
        })}
      </div>
      {hasRefine && (
        <label style={{ display: 'flex', gap: 6, marginTop: 10, fontSize: 13 }}>
          <input type="checkbox" checked={refine} onChange={(e) => setRefine(e.target.checked)} />
          为每个方法套一层 RefineCAM(多层聚合)
        </label>
      )}
    </div>
  )
}
