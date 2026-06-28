import { useEffect } from 'react'
import { api } from '../api/client'
import { useStore } from '../store'

export default function CatalogLoader() {
  const setMethods = useStore((s) => s.setMethods)
  const setModels = useStore((s) => s.setModels)
  const setModelId = useStore((s) => s.setModelId)
  const setSelectedMethods = useStore((s) => s.setSelectedMethods)
  const currentModel = useStore((s) => s.modelId)
  const currentSelections = useStore((s) => s.selectedMethods)

  useEffect(() => {
    api.methods().then((m) => {
      setMethods(m)
      // Default selection: all non-meta, non-seg methods.
      if (currentSelections.length === 0) {
        setSelectedMethods(
          m.filter((x) => !x.is_meta && x.key !== 'segeigencam' && x.key !== 'randomcam').map((x) => x.key),
        )
      }
    })
    api.models().then((m) => {
      setModels(m)
      if (!currentModel && m.length) setModelId(m[0].id)
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return null
}
