export type Label = 'good' | 'broken' | 'heavyload'
export interface Analysis {
  svm: Label; spectral: Label; cnn: Label; agreement: boolean; duration_s: number
  warnings: string[]; explanation: string; explanation_source: 'ollama' | 'fallback'
}
const labels: Label[] = ['good', 'broken', 'heavyload']
function isAnalysis(value: unknown): value is Analysis {
  if (!value || typeof value !== 'object') return false
  const r = value as Record<string, unknown>
  return labels.includes(r.svm as Label) && labels.includes(r.spectral as Label) && labels.includes(r.cnn as Label)
    && typeof r.agreement === 'boolean' && Number.isFinite(r.duration_s) && Array.isArray(r.warnings)
    && r.warnings.every(w => typeof w === 'string') && typeof r.explanation === 'string'
    && (r.explanation_source === 'ollama' || r.explanation_source === 'fallback')
    && r.agreement === (r.svm === r.spectral && r.spectral === r.cnn)
}
export class AnalysisError extends Error { constructor(public readonly status: number) { super('Analysis failed') } }
export async function analyze(file: File): Promise<Analysis> {
  const body = new FormData(); body.append('file', file)
  const response = await fetch('/api/analyze', { method: 'POST', body })
  if (!response.ok) throw new AnalysisError(response.status)
  const value: unknown = await response.json()
  if (!isAnalysis(value)) throw new AnalysisError(502)
  return value
}

export interface Comparison { comparison: string; comparison_source: 'ollama' | 'fallback' }
export async function compare(previous: Analysis, current: Analysis): Promise<Comparison> {
  const labelsOnly = ({ svm, spectral, cnn }: Analysis) => ({ svm, spectral, cnn })
  const response = await fetch('/api/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ previous: labelsOnly(previous), current: labelsOnly(current) }) })
  if (!response.ok) throw new Error('Comparison failed')
  const value: unknown = await response.json()
  if (!value || typeof value !== 'object') throw new Error('Invalid comparison')
  const r = value as Record<string, unknown>
  if (typeof r.comparison !== 'string' || (r.comparison_source !== 'ollama' && r.comparison_source !== 'fallback')) throw new Error('Invalid comparison')
  return r as unknown as Comparison
}
