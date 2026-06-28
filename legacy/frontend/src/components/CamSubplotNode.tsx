import { Group, Rect, Text } from 'react-konva'
import type { CamOverviewResult } from '../api/client'
import CamBitmap from './CamBitmap'

interface Props {
  result: CamOverviewResult
  x: number
  y: number
  width: number          // total cell width including title
  height: number         // total cell height including title
  titleHeight: number
  titleFontSize: number
  titleColor: string
  showTitle: boolean
}

export default function CamSubplotNode({
  result,
  x,
  y,
  width,
  height,
  titleHeight,
  titleFontSize,
  titleColor,
  showTitle,
}: Props) {
  const imageY = showTitle ? titleHeight : 0
  const imageH = showTitle ? height - titleHeight : height

  return (
    <Group x={x} y={y}>
      {/* background card so subplots stand out on the checkered canvas */}
      <Rect width={width} height={height} fill="#ffffff" stroke="#e4e6eb" strokeWidth={1} cornerRadius={6} />
      {showTitle && (
        <Text
          text={result.display_name}
          x={0}
          y={6}
          width={width}
          align="center"
          fontSize={titleFontSize}
          fontStyle="600"
          fontFamily="-apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif"
          fill={titleColor}
        />
      )}
      {result.status === 'ok' && result.overlay_url ? (
        <CamBitmap url={result.overlay_url} x={4} y={imageY} width={width - 8} height={imageH - 4} />
      ) : (
        <>
          <Rect
            x={4}
            y={imageY}
            width={width - 8}
            height={imageH - 4}
            fill={result.status === 'error' ? '#fee2e2' : '#f3f4f6'}
          />
          <Text
            text={result.status === 'error' ? `Error\n${result.error ?? ''}` : 'pending'}
            x={4}
            y={imageY + 8}
            width={width - 8}
            align="center"
            fontSize={12}
            fill={result.status === 'error' ? '#b91c1c' : '#6b7280'}
          />
        </>
      )}
    </Group>
  )
}
