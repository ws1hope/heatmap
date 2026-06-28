import { create } from 'zustand'
import type {
  CamOverviewResult,
  ImageInfo,
  MethodInfo,
  ModelInfo,
  Prediction,
} from './api/client'

interface GridConfig {
  columns: number
  cellSize: number      // px, square cells
  rowGap: number
  colGap: number
  titleHeight: number
  titleFontSize: number
  titleColor: string
  showTitle: boolean
}

interface AppState {
  // Static catalogs (loaded once)
  methods: MethodInfo[]
  models: ModelInfo[]
  setMethods: (m: MethodInfo[]) => void
  setModels: (m: ModelInfo[]) => void

  // Selections
  modelId: string | null
  image: ImageInfo | null
  selectedMethods: string[]
  refine: boolean
  targetLayer: string | null
  targetClass: number | null
  setModelId: (id: string) => void
  setImage: (img: ImageInfo | null) => void
  toggleMethod: (key: string) => void
  setSelectedMethods: (keys: string[]) => void
  setRefine: (b: boolean) => void
  setTargetLayer: (s: string | null) => void
  setTargetClass: (n: number | null) => void

  // Results
  overviewResults: CamOverviewResult[]
  overviewLabel: string
  overviewTargetClass: number | null
  setOverview: (results: CamOverviewResult[], label: string, tc: number) => void
  singleOverlayUrl: string | null
  singleTop5: Prediction[]
  setSingle: (url: string, top5: Prediction[]) => void

  // Grid config (AI-CAM overview)
  grid: GridConfig
  setGrid: (patch: Partial<GridConfig>) => void
}

export const useStore = create<AppState>((set) => ({
  methods: [],
  models: [],
  setMethods: (m) => set({ methods: m }),
  setModels: (m) => set({ models: m }),

  modelId: null,
  image: null,
  selectedMethods: [],
  refine: false,
  targetLayer: null,
  targetClass: null,
  setModelId: (id) => set({ modelId: id }),
  setImage: (img) => set({ image: img }),
  toggleMethod: (key) =>
    set((s) => ({
      selectedMethods: s.selectedMethods.includes(key)
        ? s.selectedMethods.filter((k) => k !== key)
        : [...s.selectedMethods, key],
    })),
  setSelectedMethods: (keys) => set({ selectedMethods: keys }),
  setRefine: (b) => set({ refine: b }),
  setTargetLayer: (s) => set({ targetLayer: s }),
  setTargetClass: (n) => set({ targetClass: n }),

  overviewResults: [],
  overviewLabel: '',
  overviewTargetClass: null,
  setOverview: (results, label, tc) =>
    set({ overviewResults: results, overviewLabel: label, overviewTargetClass: tc }),
  singleOverlayUrl: null,
  singleTop5: [],
  setSingle: (url, top5) => set({ singleOverlayUrl: url, singleTop5: top5 }),

  grid: {
    columns: 4,
    cellSize: 220,
    rowGap: 16,
    colGap: 16,
    titleHeight: 28,
    titleFontSize: 16,
    titleColor: '#1f2328',
    showTitle: true,
  },
  setGrid: (patch) => set((s) => ({ grid: { ...s.grid, ...patch } })),
}))
