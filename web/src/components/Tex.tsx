// TeX to SVG with MathJax 3, bundled (no CDN): the app stays fully static.
// Loaded lazily from Readout so the 3D scene does not wait for the MathJax chunk.
import { useMemo } from 'react'
import { mathjax } from 'mathjax-full/js/mathjax.js'
import { TeX } from 'mathjax-full/js/input/tex.js'
import { SVG } from 'mathjax-full/js/output/svg.js'
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js'
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js'
import 'mathjax-full/js/input/tex/base/BaseConfiguration.js'
import 'mathjax-full/js/input/tex/ams/AmsConfiguration.js'

const adaptor = liteAdaptor()
RegisterHTMLHandler(adaptor)
const doc = mathjax.document('', {
  InputJax: new TeX({ packages: ['base', 'ams'] }),
  OutputJax: new SVG({ fontCache: 'none' }),
})

/** Renders a TeX string; the input only ever comes from our own templates, never from users. */
export default function Tex({ children, display = false }: { children: string; display?: boolean }) {
  const html = useMemo(() => adaptor.innerHTML(doc.convert(children, { display }) as never), [children, display])
  return <span className={display ? 'tex tex-display' : 'tex'} dangerouslySetInnerHTML={{ __html: html }} />
}
