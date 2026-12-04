import type { CSSProperties } from 'react'
import type { ExportedModel, ModelName, Prediction } from '../model'
import { lazy, Suspense } from 'react'
import { FACTOR_LABELS, fmt, signed, texNum } from '../model'

const TexSvg = lazy(() => import('./Tex'))

/** MathJax formula; shows the raw TeX source until the MathJax chunk has loaded. */
function Tex({ children, display = false }: { children: string; display?: boolean }) {
  return (
    <Suspense fallback={<code className={display ? 'tex tex-display' : 'tex'}>{children}</code>}>
      <TexSvg display={display}>{children}</TexSvg>
    </Suspense>
  )
}

export interface LogEntry {
  id: number
  text: string
  delta: number
}

/** Point estimate, 95% CI for the mean and 95% PI for one car, drawn over the 2014 fleet distribution. */
function IntervalChart({ p, fleet }: { p: Prediction; fleet: number[] }) {
  const W = 460
  const lo = Math.floor(Math.min(fleet[0], p.pi[0]) / 50) * 50
  const hi = Math.ceil(Math.max(fleet[fleet.length - 1], p.pi[1]) / 50) * 50
  const x = (v: number) => 8 + ((v - lo) / (hi - lo)) * (W - 16)
  const bin = 10
  const counts = new Map<number, number>()
  for (const v of fleet) counts.set(Math.floor(v / bin) * bin, (counts.get(Math.floor(v / bin) * bin) ?? 0) + 1)
  const maxCount = Math.max(...counts.values())
  const ticks: number[] = []
  for (let t = lo; t <= hi; t += 50) ticks.push(t)
  return (
    <svg className="interval-chart" viewBox={`0 0 ${W} 132`} role="img"
      aria-label={`Ước lượng ${fmt(p.mean, 1)} g/km; khoảng tin cậy 95% ${fmt(p.ci[0], 1)} đến ${fmt(p.ci[1], 1)}; khoảng dự đoán 95% ${fmt(p.pi[0], 1)} đến ${fmt(p.pi[1], 1)}`}>
      {[...counts].map(([start, n]) => (
        <rect key={start} x={x(start) + 0.5} width={Math.max(x(start + bin) - x(start) - 1, 1)} y={58 - (n / maxCount) * 46}
          height={(n / maxCount) * 46} className={start + bin <= p.mean ? 'ic-fleet below' : 'ic-fleet'} />
      ))}
      <rect x={x(p.pi[0])} width={x(p.pi[1]) - x(p.pi[0])} y={70} height={14} className="ic-pi" />
      <rect x={x(p.ci[0])} width={Math.max(x(p.ci[1]) - x(p.ci[0]), 2)} y={90} height={14} className="ic-ci" />
      <line x1={x(p.mean)} x2={x(p.mean)} y1={8} y2={108} className="ic-point" />
      <line x1={8} x2={W - 8} y1={112} y2={112} className="ic-axis" />
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={112} y2={116} className="ic-axis" />
          <text x={x(t)} y={128} className="ic-tick">{t}</text>
        </g>
      ))}
    </svg>
  )
}

export function ResultCard(props: {
  prediction: Prediction
  model: ExportedModel
  fleet: number[]
  models: ModelName[]
  onModel: (m: ModelName) => void
}) {
  const { prediction: p, model } = props
  const sigma = Math.sqrt(model.sigma2)
  const halfCi = (p.ci[1] - p.ci[0]) / 2
  const halfPi = (p.pi[1] - p.pi[0]) / 2
  const df = model.n_train - model.features.length
  return (
    <section className="hud card" aria-labelledby="result-title">
      <div className="card-head">
        <h2 id="result-title" className="eyebrow">
          Kết quả mô hình {model.name}
        </h2>
        <div className="seg-tabs" role="group" aria-label="Chọn mô hình">
          {props.models.map((m) => (
            <button key={m} type="button" className="tab mono" aria-pressed={m === model.name} onClick={() => props.onModel(m)}>
              {m}
            </button>
          ))}
        </div>
      </div>
      <dl className="stats">
        <div className="stat">
          <dt>Trung bình mọi xe như vậy (95%)</dt>
          <dd>
            {fmt(p.ci[0], 1)} – {fmt(p.ci[1], 1)}
          </dd>
        </div>
        <div className="stat">
          <dt>Một chiếc cụ thể (95%)</dt>
          <dd>
            {fmt(p.pi[0], 1)} – {fmt(p.pi[1], 1)}
          </dd>
        </div>
        <div className="stat">
          <dt>Thải nhiều hơn</dt>
          <dd>{Math.round(p.percentile * 100)}% đội xe 2014</dd>
        </div>
      </dl>
      <figure className="interval">
        <IntervalChart p={p} fleet={props.fleet} />
        <figcaption className="interval-legend mono">
          <span><i className="key key-point" /> ước lượng {fmt(p.mean, 1)}</span>
          <span><i className="key key-ci" /> KTC 95% (trung bình)</span>
          <span><i className="key key-pi" /> KDĐ 95% (một chiếc)</span>
          <span><i className="key key-fleet" /> đội xe 2014 (g/km)</span>
        </figcaption>
      </figure>
      <div className="interval-notes">
        <p>
          <b className="accent-cyan">Khoảng tin cậy 95% cho trung bình</b>
        </p>
        <Tex display>{`\\hat y \\pm t_{0{,}975;\\,${df}}\\,\\hat\\sigma\\sqrt{h_0} = ${texNum(p.mean)} \\pm ${texNum(halfCi)} = \\left[${texNum(p.ci[0])};\\ ${texNum(p.ci[1])}\\right]`}</Tex>
        <p>
          Nếu thu thập lại dữ liệu và khớp lại mô hình nhiều lần, khoảng 95% số khoảng dựng theo cách này chứa CO₂ trung bình thật
          của mọi xe có cấu hình này. Độ rộng tỉ lệ với <Tex>{`\\sqrt{h_0}`}</Tex>, với leverage{' '}
          <Tex>{`h_0 = x_0^\\top (X^\\top X)^{-1} x_0 = ${texNum(p.leverage, 3)}`}</Tex>: cấu hình càng gần dữ liệu huấn luyện thì
          khoảng càng hẹp.
        </p>
        <p>
          <b className="accent-orange">Khoảng dự đoán 95% cho một chiếc</b>
        </p>
        <Tex display>{`\\hat y \\pm t_{0{,}975;\\,${df}}\\,\\hat\\sigma\\sqrt{1 + h_0} = ${texNum(p.mean)} \\pm ${texNum(halfPi)} = \\left[${texNum(p.pi[0])};\\ ${texNum(p.pi[1])}\\right]`}</Tex>
        <p>
          Rộng hơn khoảng tin cậy vì cộng thêm biến động giữa từng chiếc xe quanh mức trung bình,{' '}
          <Tex>{`\\hat\\sigma = ${texNum(sigma)}`}</Tex> g/km.
        </p>
      </div>
      {p.extrapolating && (
        <p className="warn" role="status">
          Cấu hình nằm xa dữ liệu huấn luyện (leverage {fmt(p.leverage, 3)} &gt; {fmt(model.leverage_limit, 3)}): con số là ngoại
          suy.
        </p>
      )}
      <p className="model-line mono">
        {model.description} · R² test {fmt(model.metrics.R2, 3)} · RMSE test {fmt(model.metrics.RMSE, 1)} · RMSE CV{' '}
        {fmt(model.metrics.CV_RMSE_mean, 1)} ± {fmt(model.metrics.CV_RMSE_std, 1)} g/km
      </p>
    </section>
  )
}

export function WhyCard({ prediction }: { prediction: Prediction }) {
  const rows = [...prediction.contributions].sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
  const max = Math.max(...rows.map((c) => Math.abs(c.value)), 1)
  return (
    <section className="hud card" aria-labelledby="why-title">
      <h2 id="why-title" className="eyebrow">
        Vì sao ra con số này
      </h2>
      <ul className="why">
        <li>
          <span>Hệ số chặn</span>
          <span className="why-track" aria-hidden="true" />
          <span className="mono">{fmt(prediction.intercept, 1)}</span>
        </li>
        {rows.map((c) => (
          <li key={c.factor}>
            <span>{FACTOR_LABELS[c.factor]}</span>
            <span className="why-track" aria-hidden="true">
              <span className={`why-fill ${c.value < 0 ? 'neg' : 'pos'}`} style={{ '--w': `${(Math.abs(c.value) / max) * 50}%` } as CSSProperties} />
            </span>
            <span className={`mono ${c.value < 0 ? 'down' : c.value > 0 ? 'up' : ''}`}>{signed(c.value)}</span>
          </li>
        ))}
      </ul>
    </section>
  )
}

export function LogCard({ entries }: { entries: LogEntry[] }) {
  return (
    <section className="hud card" aria-labelledby="log-title">
      <h2 id="log-title" className="eyebrow">
        Nhật ký thay đổi
      </h2>
      {entries.length === 0 ? (
        <p className="muted">Chỉnh một thông số: mô hình 3D đổi theo, camera tới đúng bộ phận, và dòng nhật ký ghi lại CO₂ tăng hay giảm bao nhiêu.</p>
      ) : (
        <ol className="log">
          {entries.map((e) => (
            <li key={e.id}>
              <span>{e.text}</span>
              <span className={`mono ${e.delta > 0 ? 'up' : 'down'}`}>{signed(e.delta)} g/km</span>
            </li>
          ))}
        </ol>
      )}
    </section>
  )
}
