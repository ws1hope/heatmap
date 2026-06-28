import { useEffect, useRef } from 'react'
import { Image as KImage } from 'react-konva'
import useImage from 'use-image'

interface Props {
  url: string
  x: number
  y: number
  width: number
  height: number
}

/** A bitmap node that re-renders Konva when the image finishes loading. */
export default function CamBitmap({ url, x, y, width, height }: Props) {
  const [img] = useImage(url, 'anonymous')
  const ref = useRef<any>(null)
  useEffect(() => {
    if (img && ref.current) {
      ref.current.getLayer()?.batchDraw()
    }
  }, [img])
  if (!img) return null
  return (
    <KImage ref={ref} image={img} x={x} y={y} width={width} height={height} listening={false} />
  )
}
