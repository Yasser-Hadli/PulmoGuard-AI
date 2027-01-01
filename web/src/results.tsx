import { CircleCheck, TriangleAlert } from 'lucide-react'

export type Output = { status: string; model?: string; score?: number; threshold?: number; label?: string; mask_state?: string; surface_pct?: number; raw_surface_pct?: number; gate_status?: string; gate_threshold?: number }
export type Exam = { id: string; filename: string; status: string; created_at: string; images: Record<string,string>; outputs: Record<string, Output> }
export type Check = { status: 'ok' | 'partial' | 'warning' | 'unchecked'; notes: string[] }

const classificationLabels: Record<string, string> = { positive: 'Positif', negative: 'Négatif' }
const num = (value: number | undefined, digits = 2) => value === undefined ? '—' : value.toLocaleString('fr-FR', { maximumFractionDigits: digits })

export function CheckNotes({check}: {check: Check}) {
  if (check.status === 'warning') return <div className="check warning"><TriangleAlert size={15}/>
    <div><strong>À vérifier</strong>{check.notes.map(note => <p key={note}>{note}</p>)}</div></div>
  if (check.status === 'partial') return <details className="check muted"><summary>Contrôle automatique : {check.notes.length} phrase{check.notes.length > 1 ? 's' : ''} à nuancer</summary>
    {check.notes.map(note => <p key={note}>{note}</p>)}</details>
  if (check.status === 'unchecked') return <p className="check muted">Cette réponse n’a pas été contrôlée par le vérificateur.</p>
  return <p className="check muted"><CircleCheck size={15}/> Contrôle automatique sans écart relevé.</p>
}

export function Results({exam}: {exam: Exam}) {
  const { classification, segmentation, regression } = exam.outputs
  const maskShown = segmentation?.status === 'ok' && segmentation.mask_state === 'ok' && (segmentation.surface_pct ?? 0) > 0
  const negativeWithMask = classification?.status === 'ok' && classification.label === 'negative' && maskShown
  const positiveWithoutMask = classification?.status === 'ok' && classification.label === 'positive' && segmentation?.status === 'ok' && !maskShown
  return <>
    <div className="readings">
      <Result title="Classification" model="V8" output={classification}
        value={classificationLabels[classification?.label ?? ''] ?? '—'}
        subtitle={`Score ${num(classification?.score, 3)} · seuil ${num(classification?.threshold, 3)}`}/>
      <Result title="Segmentation" model="U-Net V9" output={segmentation} value={num(segmentation?.surface_pct) + ' %'}
        subtitle={segmentation?.mask_state === 'mask_suppressed' ? 'Masque retiré par le filtre' : segmentation?.mask_state === 'mask_empty' ? 'Masque vide' : 'Surface du masque affiché'}/>
      <Result title="Régression" model="V7b_ft" output={regression} value={num(regression?.surface_pct) + ' %'} subtitle="Estimation de la surface de l’image"/>
    </div>
    {negativeWithMask && <p className="result-note">Le score ({num(classification?.score, 4)}) est sous le seuil de classification ({num(classification?.threshold, 4)}), donc la radio est classée négative.
      Il reste au-dessus du seuil du filtre{segmentation?.gate_threshold === undefined ? '' : ` (${num(segmentation.gate_threshold, 4)})`}, plus prudent, donc la zone proposée reste affichée pour relecture.</p>}
    {positiveWithoutMask && <p className="result-note">La radio est classée positive, mais aucune zone n’est affichée. Relis l’image originale.</p>}
    <p className="disclaimer">Prototype de recherche. Ces résultats ne constituent pas un diagnostic.</p>
  </>
}

function Result({title, model, output, value, subtitle}: {title: string; model: string; output: Output | undefined; value: string; subtitle: string}) {
  return <div className="reading"><div><strong>{title}</strong><small>{output?.model ?? model}</small></div>
    {output?.status === 'ok' ? <div className="reading-value"><strong>{value}</strong><small>{subtitle}</small></div>
      : <span className="waiting">{output?.status === 'unavailable' ? 'Indisponible' : output?.status === 'running' ? 'En cours…' : 'En attente'}</span>}
  </div>
}
