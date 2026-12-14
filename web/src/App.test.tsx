import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'

const result = { svm: 'good', spectral: 'good', cnn: 'broken', agreement: false, duration_s: 3,
  warnings: ['disagreement'], explanation: 'Модели дали разные ответы.', explanation_source: 'fallback' }
const ok = (payload: unknown) => ({ ok: true, status: 200, json: async () => payload })
const file = () => new File(['RIFF'], 'motor.wav', { type: 'audio/wav' })

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn())
  URL.createObjectURL = vi.fn(() => 'blob:test')
  URL.revokeObjectURL = vi.fn()
})
afterEach(() => vi.unstubAllGlobals())

async function chooseAndRun() {
  await userEvent.upload(screen.getByLabelText(/выберите wav/i), file())
  await userEvent.click(screen.getByRole('button', { name: /анализировать/i }))
}

describe('MachineSound', () => {
  it('показывает выбранный WAV, ожидание, три ответа и расхождение', async () => {
    let resolve!: (value: Response) => void
    vi.mocked(fetch).mockReturnValueOnce(new Promise(r => { resolve = r }))
    render(<App />)
    expect(screen.getByRole('button', { name: /анализировать/i })).toBeDisabled()
    await chooseAndRun()
    expect(screen.getByText('motor.wav')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: /анализируем запись/i })).toBeInTheDocument()
    expect(screen.getByLabelText(/прослушать запись/i)).toBeInTheDocument()
    resolve(ok(result) as Response)
    expect(await screen.findByText(/модели дали разные ответы/i)).toBeInTheDocument()
    expect(screen.getByText(/локальное пояснение/i)).toBeInTheDocument()
    expect(screen.getByText(/сходство с неисправностью/i)).toBeInTheDocument()
  })

  it('показывает ошибку 422 и удаляет старый результат перед повтором', async () => {
    vi.mocked(fetch).mockResolvedValueOnce(ok(result) as Response)
      .mockResolvedValueOnce({ ok: false, status: 422, json: async () => ({ error: 'invalid_wav' }) } as Response)
    render(<App />); await chooseAndRun()
    expect(await screen.findByText(/модели дали разные ответы/i)).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: /анализировать/i }))
    expect(screen.queryByText(/модели дали разные ответы/i)).not.toBeInTheDocument()
    expect(await screen.findByRole('alert')).toHaveTextContent(/не удалось прочитать wav/i)
  })

  it('передаёт файл под нужным полем и освобождает ссылку при замене', async () => {
    vi.mocked(fetch).mockResolvedValue(ok(result) as Response)
    render(<App />); await chooseAndRun()
    await screen.findByText(/модели дали разные ответы/i)
    const [url, options] = vi.mocked(fetch).mock.calls[0]
    expect(url).toBe('/api/analyze')
    expect((options?.body as FormData).get('file')).toBeInstanceOf(File)
    await userEvent.upload(screen.getByLabelText(/выберите wav/i), new File(['new'], 'new.wav', { type: 'audio/wav' }))
    await waitFor(() => expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test'))
    expect(screen.queryByText(/модели дали разные ответы/i)).not.toBeInTheDocument()
  })
})

describe('проверка входа и ответа', () => {
  it('не отправляет WAV больше 16 МиБ', async () => {
    render(<App />)
    await userEvent.upload(screen.getByLabelText(/выберите wav/i), new File([new Uint8Array(16 * 1024 * 1024 + 1)], 'big.wav', { type: 'audio/wav' }))
    expect(screen.getByRole('alert')).toHaveTextContent(/превышает ограничение/i)
    expect(screen.getByRole('button', { name: /анализировать/i })).toBeDisabled()
    expect(fetch).not.toHaveBeenCalled()
  })
  it('отклоняет ответ с несогласованными метками', async () => {
    vi.mocked(fetch).mockResolvedValueOnce(ok({ ...result, agreement: true }) as Response)
    render(<App />); await chooseAndRun()
    expect(await screen.findByRole('alert')).toHaveTextContent(/не удалось выполнить анализ/i)
    expect(screen.queryByText(/модели дали разные ответы/i)).not.toBeInTheDocument()
  })
})
