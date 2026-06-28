import { useStore } from '../store'

export default function ModelPicker() {
  const models = useStore((s) => s.models)
  const modelId = useStore((s) => s.modelId)
  const setModelId = useStore((s) => s.setModelId)

  return (
    <select
      value={modelId ?? ''}
      onChange={(e) => setModelId(e.target.value)}
      style={{ width: '100%' }}
    >
      {models.map((m) => (
        <option key={m.id} value={m.id}>
          {m.display_name}
        </option>
      ))}
    </select>
  )
}
