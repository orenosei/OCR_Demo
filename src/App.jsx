import { useEffect, useMemo, useState } from 'react'
import { createWorker } from 'tesseract.js'

function clampByte(value) {
  return Math.max(0, Math.min(255, value | 0))
}

async function fileToImage(file) {
  if (typeof createImageBitmap === 'function') {
    return await createImageBitmap(file)
  }

  const dataUrl = await new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new Error('Không đọc được file ảnh'))
    reader.readAsDataURL(file)
  })

  const img = await new Promise((resolve, reject) => {
    const image = new Image()
    image.onload = () => resolve(image)
    image.onerror = () => reject(new Error('Không load được ảnh'))
    image.src = dataUrl
  })

  return img
}

function otsuThreshold(hist, total) {
  let sum = 0
  for (let i = 0; i < 256; i++) sum += i * hist[i]

  let sumB = 0
  let wB = 0
  let wF = 0
  let maxVar = 0
  let threshold = 128

  for (let t = 0; t < 256; t++) {
    wB += hist[t]
    if (wB === 0) continue
    wF = total - wB
    if (wF === 0) break

    sumB += t * hist[t]
    const mB = sumB / wB
    const mF = (sum - sumB) / wF
    const between = wB * wF * (mB - mF) * (mB - mF)

    if (between > maxVar) {
      maxVar = between
      threshold = t
    }
  }

  return threshold
}

async function preprocessForOcr(file) {
  const img = await fileToImage(file)

  const srcWidth = img.width
  const srcHeight = img.height

  // Scale up to help OCR on small text, but cap to keep it fast.
  const maxDim = 2200
  const scale = Math.min(2, maxDim / Math.max(srcWidth, srcHeight))
  const width = Math.max(1, Math.round(srcWidth * scale))
  const height = Math.max(1, Math.round(srcHeight * scale))

  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height

  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('Không tạo được canvas context')

  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(img, 0, 0, width, height)

  const imageData = ctx.getImageData(0, 0, width, height)
  const data = imageData.data

  // 1) Grayscale + build histogram
  const hist = new Array(256).fill(0)
  for (let i = 0; i < data.length; i += 4) {
    const r = data[i]
    const g = data[i + 1]
    const b = data[i + 2]
    const gray = (0.299 * r + 0.587 * g + 0.114 * b) | 0
    data[i] = gray
    data[i + 1] = gray
    data[i + 2] = gray
    hist[gray]++
  }

  // 2) Contrast stretch (simple, fast)
  let lo = 0
  let hi = 255
  while (lo < 255 && hist[lo] === 0) lo++
  while (hi > 0 && hist[hi] === 0) hi--
  const range = Math.max(1, hi - lo)
  for (let i = 0; i < data.length; i += 4) {
    const v = data[i]
    const stretched = clampByte(((v - lo) * 255) / range)
    data[i] = stretched
    data[i + 1] = stretched
    data[i + 2] = stretched
  }

  // 3) Otsu binarization (helps separate letters/background)
  const hist2 = new Array(256).fill(0)
  for (let i = 0; i < data.length; i += 4) hist2[data[i]]++
  const t = otsuThreshold(hist2, width * height)

  for (let i = 0; i < data.length; i += 4) {
    const v = data[i]
    const bw = v > t ? 255 : 0
    data[i] = bw
    data[i + 1] = bw
    data[i + 2] = bw
  }

  ctx.putImageData(imageData, 0, 0)
  return canvas
}

export default function App() {
  const [lang, setLang] = useState('vie')
  const [selectedFile, setSelectedFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [processedPreviewUrl, setProcessedPreviewUrl] = useState('')
  const [usePreprocess, setUsePreprocess] = useState(true)
  const [status, setStatus] = useState('Chọn ảnh để bắt đầu')
  const [progress, setProgress] = useState(0)
  const [output, setOutput] = useState('')
  const [busy, setBusy] = useState(false)
  const [lastRunMs, setLastRunMs] = useState(null)

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl('')
      return
    }
    const url = URL.createObjectURL(selectedFile)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [selectedFile])

  const canRun = useMemo(() => Boolean(selectedFile) && !busy, [selectedFile, busy])

  async function runOcr() {
    if (!selectedFile || busy) return

    setBusy(true)
    setOutput('')
    setProgress(0)
    setLastRunMs(null)
    setStatus('Đang tải worker (local)…')

    const initTimeoutMs = 30_000
    const timeoutId = window.setTimeout(() => {
      setStatus('reload trang (F5).')
    }, initTimeoutMs)

    let worker
    try {
      worker = await createWorker(lang, undefined, {
        workerPath: '/tesseract/worker.min.js',
        corePath: '/tesseract-core',
        logger: (m) => {
          if (m?.status) setStatus(String(m.status))
          if (typeof m?.progress === 'number') {
            setProgress(Math.min(1, Math.max(0, m.progress)))
          }
        },
      })

      window.clearTimeout(timeoutId)

      const ocrStart = performance.now()
      let imageForOcr = selectedFile

      if (usePreprocess) {
        setStatus('Tiền xử lý ảnh…')
        const canvas = await preprocessForOcr(selectedFile)
        imageForOcr = canvas
        try {
          setProcessedPreviewUrl(canvas.toDataURL('image/png'))
        } catch {
          setProcessedPreviewUrl('')
        }
      } else {
        setProcessedPreviewUrl('')
      }

      // A couple of settings that often help keep spacing more natural.
      await worker.setParameters({
        preserve_interword_spaces: '1',
        user_defined_dpi: '300',
      })

      setStatus('Đang nhận dạng…')
      const result = await worker.recognize(imageForOcr)
      setOutput((result?.data?.text || '').trim())
      setStatus('Hoàn tất')
      setProgress(1)
      setLastRunMs(Math.round(performance.now() - ocrStart))
    } catch (err) {
      console.error(err)
      setStatus(err instanceof Error ? err.message : 'Có lỗi xảy ra khi OCR')
    } finally {
      window.clearTimeout(timeoutId)
      try {
        await worker?.terminate?.()
      } catch {
        // ignore
      }
      setBusy(false)
    }
  }

  return (
    <main className="min-h-screen bg-gray-50 text-gray-900">
      <div className="mx-auto max-w-[1280px] px-4 py-8">
        <header className="flex flex-col gap-1">
          <h1 className="text-[28px] font-semibold tracking-tight">Tesseract.js OCR Demo</h1>
        </header>

        <section className="mt-5 rounded-2xl border border-gray-200 bg-white p-5 shadow-sm">
          <div className="grid grid-cols-1 items-end gap-3 md:grid-cols-[1fr_240px_200px_160px]">
            <label className="grid gap-1.5">
              <span className="text-xs text-gray-700">Ảnh</span>
              <input
                type="file"
                accept="image/*"
                disabled={busy}
                className="w-full rounded-xl border border-gray-200 bg-white px-3 py-2.5 shadow-sm outline-none focus-visible:border-gray-300 focus-visible:ring-2 focus-visible:ring-gray-900/10"
                onChange={(e) => {
                  const file = e.target.files?.[0] || null
                  setSelectedFile(file)
                  setOutput('')
                  setProgress(0)
                  setStatus(file ? 'Sẵn sàng' : 'Chọn ảnh để bắt đầu')
                }}
              />
            </label>

            <label className="grid gap-1.5">
              <span className="text-xs text-gray-700">Ngôn ngữ</span>
              <select
                disabled={busy}
                value={lang}
                className="w-full rounded-xl border border-gray-200 bg-white px-3 py-2.5 shadow-sm outline-none focus-visible:border-gray-300 focus-visible:ring-2 focus-visible:ring-gray-900/10"
                onChange={(e) => setLang(e.target.value)}
              >
                <option value="eng">English (eng)</option>
                <option value="vie">Tiếng Việt (vie)</option>
              </select>
            </label>

            <label className="grid gap-1.5">
              <span className="text-xs text-gray-700">Tiền xử lý</span>
              <label className="flex items-center justify-between gap-3 rounded-xl border border-gray-200 bg-white px-3 py-2.5 shadow-sm">
                <span className="text-sm text-gray-800">{usePreprocess ? 'Bật' : 'Tắt'}</span>
                <input
                  type="checkbox"
                  checked={usePreprocess}
                  disabled={busy}
                  className="h-4 w-4 accent-gray-900"
                  onChange={(e) => setUsePreprocess(e.target.checked)}
                />
              </label>
            </label>

            <button
              type="button"
              disabled={!canRun}
              className="rounded-xl border border-gray-900 bg-gray-900 px-3 py-2.5 font-medium text-white shadow-sm transition-colors hover:bg-gray-800 disabled:cursor-not-allowed disabled:opacity-70"
              onClick={runOcr}
            >
              {busy ? 'Đang OCR…' : 'OCR'}
            </button>
          </div>

          <div className="mt-4 rounded-xl border border-gray-200 bg-gray-50 p-3">
            <div className="grid gap-2 md:grid-cols-3">
              <div className="flex items-baseline gap-2">
                <span className="text-xs text-gray-600">Trạng thái:</span>
                <span className="text-sm text-gray-900">{status}</span>
              </div>

              <div className="flex items-baseline gap-2">
                <span className="text-xs text-gray-600">Thời gian:</span>
                <span className="text-sm text-gray-900">{typeof lastRunMs === 'number' ? `${lastRunMs} ms` : '—'}</span>
              </div>
            </div>
            <progress className="mt-2 h-3 w-full" value={progress} max="1" />
          </div>

          <div className="mt-5 grid grid-cols-1 gap-5 md:grid-cols-2">
            <div className="space-y-4">
              <div>
                <h2 className="mb-2 text-sm font-semibold text-gray-900">Xem trước ảnh</h2>
                <div className="flex min-h-[240px] items-center justify-center rounded-2xl border border-dashed border-gray-300 bg-gray-50 p-3">
                  {previewUrl ? (
                    <img className="max-h-[420px] max-w-full" src={previewUrl} alt="Preview" />
                  ) : (
                    <span className="text-xs text-gray-500">Chưa có ảnh</span>
                  )}
                </div>
              </div>

              {processedPreviewUrl ? (
                <div>
                  <h2 className="mb-2 text-sm font-semibold text-gray-900">Sau tiền xử lý</h2>
                  <div className="flex min-h-[240px] items-center justify-center rounded-2xl border border-dashed border-gray-300 bg-gray-50 p-3">
                    <img
                      className="max-h-[420px] max-w-full"
                      src={processedPreviewUrl}
                      alt="Preprocessed preview"
                    />
                  </div>
                </div>
              ) : null}
            </div>

            <div>
              <h2 className="mb-2 text-sm font-semibold text-gray-900">Kết quả</h2>
              <textarea
                className="w-full resize-y rounded-2xl border border-gray-200 bg-white p-3 font-mono text-sm leading-relaxed shadow-sm outline-none focus-visible:border-gray-300 focus-visible:ring-2 focus-visible:ring-gray-900/10"
                rows={14}
                placeholder="Text OCR..."
                readOnly
                value={output}
              />
            </div>
          </div>
        </section>
      </div>
    </main>
  )
}
