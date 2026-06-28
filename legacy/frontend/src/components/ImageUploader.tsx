import { useCallback, useState } from 'react'
import { api } from '../api/client'
import { useStore } from '../store'

export default function ImageUploader() {
  const image = useStore((s) => s.image)
  const setImage = useStore((s) => s.setImage)
  const [over, setOver] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const onFile = useCallback(
    async (file: File) => {
      setError(null)
      try {
        const info = await api.uploadImage(file)
        setImage(info)
      } catch (e: any) {
        setError(e?.response?.data?.detail ?? e?.message ?? 'upload failed')
      }
    },
    [setImage],
  )

  return (
    <div>
      <div
        className={`dropzone ${over ? 'over' : ''}`}
        onClick={() => document.getElementById('image-input')?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          setOver(true)
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setOver(false)
          const f = e.dataTransfer.files?.[0]
          if (f) onFile(f)
        }}
      >
        {image ? '点击或拖拽上传新图' : '拖拽图片到此处,或点击选择'}
      </div>
      <input
        id="image-input"
        type="file"
        accept="image/*"
        style={{ display: 'none' }}
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) onFile(f)
        }}
      />
      {image && (
        <img className="thumb" src={image.url} alt="uploaded preview" />
      )}
      {error && <div className="error">{error}</div>}
    </div>
  )
}
