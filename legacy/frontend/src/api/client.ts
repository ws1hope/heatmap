import axios from 'axios'

const http = axios.create({ baseURL: '' })

export interface MethodInfo {
  key: string
  display_name: string
  requires_grad: boolean
  overrides_target_layers: boolean
  is_meta: boolean
  paper_url?: string | null
  notes?: string | null
}

export interface ModelInfo {
  id: string
  display_name: string
  source: 'preset' | 'pytorch_upload' | 'onnx_upload'
  architecture: string
  input_size: number
  default_target_layer?: string | null
  reshape_kind: 'none' | 'vit' | 'swin'
  supports_gradients: boolean
}

export interface ImageInfo {
  id: string
  url: string
  width: number
  height: number
}

export interface Prediction {
  class_idx: number
  label: string
  score: number
}

export interface CamSingleResponse {
  method: string
  overlay_url: string
  heatmap_url: string
  target_class: number
  top5: Prediction[]
  time_ms: number
}

export interface CamOverviewResult {
  method: string
  display_name: string
  status: 'ok' | 'error' | 'skipped'
  overlay_url?: string | null
  time_ms?: number | null
  error?: string | null
}

export interface CamOverviewResponse {
  target_class: number
  label: string
  results: CamOverviewResult[]
}

export const api = {
  methods: () => http.get<MethodInfo[]>('/api/methods').then((r) => r.data),
  models: () => http.get<ModelInfo[]>('/api/models').then((r) => r.data),
  uploadImage: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return http
      .post<ImageInfo>('/api/images', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      .then((r) => r.data)
  },
  camSingle: (body: {
    image_id: string
    model_id: string
    method: string
    target_class?: number | null
    target_layer?: string | null
    refine?: boolean
    aug_smooth?: boolean
    eigen_smooth?: boolean
    image_weight?: number
  }) => http.post<CamSingleResponse>('/api/cam/single', body).then((r) => r.data),
  camOverview: (body: {
    image_id: string
    model_id: string
    methods: string[]
    target_class?: number | null
    target_layer?: string | null
    refine?: boolean
    image_weight?: number
  }) => http.post<CamOverviewResponse>('/api/cam/overview', body).then((r) => r.data),
}
