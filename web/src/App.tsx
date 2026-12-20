import { useEffect, useState } from 'react'
import { analyze, compare, AnalysisError, type Analysis, type Comparison, type Label } from './api'

const MAX_BYTES = 16 * 1024 * 1024
const labelText: Record<Label, string> = { good: 'Сходство с нормой', broken: 'Сходство с неисправностью', heavyload: 'Сходство с высокой нагрузкой' }
const methods = [{ key: 'svm', name: 'SVM · MFCC', detail: 'Тембральные признаки' }, { key: 'spectral', name: 'SVM · спектр', detail: 'Устойчивые частоты' }, { key: 'cnn', name: 'CNN', detail: 'Mel-спектрограмма' }] as const
function errorText(error: unknown): string {
  if (error instanceof AnalysisError) {
    if (error.status === 422) return 'Не удалось прочитать WAV. Проверьте файл, длительность и наличие звука.'
    if (error.status === 413) return 'Файл превышает ограничение 16 МиБ.'
    if (error.status === 503) return 'Сервис анализа сейчас недоступен. Попробуйте позже.'
  }
  return 'Не удалось выполнить анализ. Проверьте соединение и попробуйте ещё раз.'
}
export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [pair, setPair] = useState<{ previous: Analysis | null; current: Analysis | null }>({ previous: null, current: null })
  const result = pair.current
  const [comparison, setComparison] = useState<Comparison | null>(null)
  const [comparing, setComparing] = useState(false)
  const [comparisonError, setComparisonError] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    if (!file) { setPreview(null); return }
    const url = URL.createObjectURL(file); setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  function select(next: File | undefined) {
    setError('')
    if (!next) { setFile(null); return }
    if (!next.name.toLowerCase().endsWith('.wav')) { setFile(null); setError('Выберите файл с расширением WAV.'); return }
    if (next.size > MAX_BYTES) { setFile(null); setError('Файл превышает ограничение 16 МиБ.'); return }
    setFile(next)
  }
  async function submit() {
    if (!file || loading) return
    setError(''); setLoading(true)
    try { const next = await analyze(file); setPair(old => ({ previous: old.current, current: next })); setComparison(null); setComparisonError('') } catch (err) { setError(errorText(err)) } finally { setLoading(false) }
  }
  async function runComparison() {
    if (!pair.previous || !pair.current || comparing) return
    setComparing(true); setComparisonError('')
    try { setComparison(await compare(pair.previous, pair.current)) } catch { setComparisonError('Не удалось получить сравнение. Попробуйте ещё раз.') } finally { setComparing(false) }
  }
  return <div className="app-shell">
    <header className="topbar"><div className="brand"><span className="brand-mark" aria-hidden="true">∿</span><span>MachineSound <b>AI</b></span></div><span className="top-label">Учебный проект <span> / </span> 03</span></header>
    <main>
      <section className="hero" aria-labelledby="page-title"><p className="eyebrow"><span className="status-dot" /> ИССЛЕДОВАНИЕ ЗВУКА</p><h1 id="page-title">Анализ звука<br /> <em>двигателя</em></h1><p className="intro">Загрузите запись и сравните ответы трёх моделей. Они покажут, на какие образцы из учебного набора похож звук.</p></section>
      <div className="workspace">
        <section className="panel upload-panel" aria-labelledby="upload-title"><div className="section-heading"><div><p className="section-index">01 / ЗАПИСЬ</p><h2 id="upload-title">Добавьте звук</h2></div><span className="section-icon" aria-hidden="true">↗</span></div>
          <p className="section-copy">Выберите запись работающего двигателя. Перед анализом её можно прослушать.</p>
          <label className={`upload-zone ${file ? 'has-file' : ''}`} htmlFor="audio-file"><span className="upload-symbol" aria-hidden="true">↑</span><span className="upload-title">{file ? 'Заменить файл' : 'Выберите WAV-файл'}</span><span className="upload-hint">Нажмите, чтобы открыть проводник</span></label>
          <input id="audio-file" className="file-input" type="file" accept=".wav,audio/wav,audio/x-wav" aria-label="Выберите WAV" disabled={loading} onChange={event => select(event.target.files?.[0])} />
          <div className="constraints"><span>WAV</span><span>1–30 секунд</span><span>до 16 МиБ</span><span>моно или стерео</span></div>
          {file && <div className="file-preview"><div className="file-line"><span className="file-badge" aria-hidden="true">♪</span><div className="file-info"><strong>{file.name}</strong><span>{(file.size / (1024 * 1024)).toFixed(2)} МиБ</span></div></div>{preview && <audio controls src={preview} aria-label="Прослушать запись" />}</div>}
          {error && <p className="error" role="alert">{error}</p>}
          <button type="button" className="primary-button" onClick={submit} disabled={!file || loading || comparing}>{loading ? 'Анализируем запись…' : 'Анализировать'}<span aria-hidden="true">↗</span></button><p className="privacy-note">Файл используется для анализа. В журнале сохраняется только сводка результата.</p>
        </section>
        <section className="panel result-panel" aria-labelledby="result-title" aria-live="polite" aria-busy={loading}><div className="section-heading"><div><p className="section-index">02 / РЕЗУЛЬТАТ</p><h2 id="result-title">Ответы моделей</h2></div><span className="section-icon" aria-hidden="true">∿</span></div>
          {loading ? <div className="empty-state"><span className="pulse" aria-hidden="true" /><h3>Анализируем запись</h3><p>Обрабатываем звук и собираем ответы моделей.</p></div> : result ? <div className="results">
            <p className="duration">Последний успешно выполненный анализ</p>
            <div className={`agreement ${result.agreement ? 'is-agreed' : ''}`}><span aria-hidden="true">{result.agreement ? '✓' : '!'}</span><div><strong>{result.agreement ? 'Ответы совпадают' : 'Ответы моделей различаются'}</strong><p>{result.agreement ? 'Все три модели выбрали одну категорию.' : 'Сравните результаты и повторите запись в более тихих условиях.'}</p></div></div>
            <div className="model-list">{methods.map(method => <div className="model-row" key={method.key}><div><strong>{method.name}</strong><span>{method.detail}</span></div><b className={`model-label ${result[method.key]}`}>{labelText[result[method.key]]}</b></div>)}</div>
            <div className="explanation"><p className="section-index">ПОЯСНЕНИЕ</p><p>{result.explanation}</p><small>{result.explanation_source === 'fallback' ? 'Локальное пояснение · модель пояснений недоступна или её ответ не подошёл' : 'Проверенное пояснение · Qwen'}</small>{pair.previous && <div className="comparison"><button className="comparison-button" type="button" onClick={runComparison} disabled={comparing}>{comparing ? 'Сравниваем…' : 'Сравнить с предыдущей записью'}</button>{comparison && <><p className="comparison-text">{comparison.comparison}</p><small>{comparison.comparison_source === 'fallback' ? 'Локальное сравнение' : 'Проверенное сравнение · Qwen'}</small></>}{comparisonError && <p role="alert">{comparisonError}</p>}</div>}</div><p className="duration">Длительность записи: {result.duration_s.toFixed(1)} с</p>
          </div> : <div className="empty-state"><div className="wave-art" aria-hidden="true"><i/><i/><i/><i/><i/><i/><i/><i/><i/><i/><i/></div><h3>Здесь появится результат</h3><p>Выберите WAV-файл и запустите анализ. Каждый метод покажет свой ответ.</p></div>}
        </section>
      </div>
      <aside className="notice"><span aria-hidden="true">i</span><div><strong>Важно об интерпретации</strong><p>Это учебное исследование, а не диагностика оборудования. Модели сравнивают звук с ограниченным набором записей и не определяют причину неисправности. Для оценки состояния обратитесь к специалисту.</p></div></aside>
    </main><footer><span>MachineSound AI <b> / </b> учебный проект</span><span>ЗВУК · ДАННЫЕ · ИССЛЕДОВАНИЕ</span></footer>
  </div>
}
