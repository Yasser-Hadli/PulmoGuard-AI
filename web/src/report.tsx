import { useEffect, useState } from 'react'
import { Download, FileText } from 'lucide-react'
import { API, json, request } from './api'

type Opinion = 'pending' | 'agree' | 'disagree' | 'uncertain'
type Report = { status: 'draft' | 'validated'; opinion: Opinion; content: string; comment: string; author: string; validated_by: string | null; validated_at: string | null }

const opinions: Record<Opinion, string> = {
  pending: 'Choisir un avis', agree: 'D’accord avec l’analyse', disagree: 'En désaccord avec l’analyse', uncertain: 'Incertain',
}

export function ReportPanel({folderId, examId, readOnly}: {folderId: string; examId: string; readOnly: boolean}) {
  const path = `/folders/${folderId}/exams/${examId}/report`
  const [report, setReport] = useState<Report | null>(null)
  const [loaded, setLoaded] = useState(false)
  const [pending, setPending] = useState(false)
  const [changed, setChanged] = useState(false)
  const [confirming, setConfirming] = useState(false)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  useEffect(() => {
    let current = true
    request<Report | null>(path).then(value => { if (current) { setReport(value); setLoaded(true) } })
      .catch(failure => { if (current) setError(failure.message) })
    return () => { current = false }
  }, [path])

  async function run(action: () => Promise<Report>, done: string) {
    setPending(true); setError(''); setNotice('')
    try { setReport(await action()); setChanged(false); setNotice(done) }
    catch (failure) { setError((failure as Error).message) }
    finally { setPending(false); setConfirming(false) }
  }
  const save = () => request<Report>(path, { ...json({ content: report!.content, comment: report!.comment, opinion: report!.opinion }), method: 'PUT' })
  function edit(values: Partial<Report>) { setReport(current => current && { ...current, ...values }); setChanged(true); setNotice('') }

  const editable = !readOnly && report?.status === 'draft'
  return <section className="report" aria-label="Compte rendu">
    <header className="report-heading"><h3><FileText size={16}/> Compte rendu</h3>
      {report && <span className={`badge ${report.status}`}>{report.status === 'validated' ? 'Validé' : 'Brouillon'}</span>}</header>
    {error && <p className="error" role="alert">{error}</p>}
    {notice && <p className="success" role="status">{notice}</p>}
    {loaded && !report && (readOnly ? <p className="muted">Aucun compte rendu pour cet examen.</p>
      : <button className="outline" disabled={pending} onClick={() => void run(() => request<Report>(path, { method: 'POST' }), 'Brouillon créé. Relis le texte et donne ton avis.')}>Préparer le compte rendu</button>)}
    {report && editable && <div className="patient-form">
      <label>Résultats<textarea rows={8} maxLength={6000} value={report.content} onChange={event => edit({ content: event.target.value })}/></label>
      <label>Avis du médecin<select value={report.opinion} onChange={event => edit({ opinion: event.target.value as Opinion })}>
        {Object.entries(opinions).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
      </select></label>
      <label>Commentaire<textarea rows={3} maxLength={3000} value={report.comment} onChange={event => edit({ comment: event.target.value })}/></label>
      {confirming ? <div className="confirm"><p>Après validation, le compte rendu ne pourra plus être modifié.</p>
        <div className="patient-actions">
          <button className="primary" disabled={pending} onClick={() => void run(async () => { await save(); return request<Report>(`${path}/validate`, { method: 'POST' }) }, 'Compte rendu validé.')}>Confirmer</button>
          <button className="outline" disabled={pending} onClick={() => setConfirming(false)}>Annuler</button>
        </div></div>
        : <div className="patient-actions">
          <button className="outline" disabled={pending || !changed || !report.content.trim()} onClick={() => void run(save, 'Brouillon enregistré.')}>Enregistrer</button>
          <button className="primary" disabled={pending || report.opinion === 'pending' || !report.content.trim()} onClick={() => setConfirming(true)}>Valider</button>
        </div>}
    </div>}
    {report && !editable && <div className="report-text">
      <p>{report.content}</p>
      <p><strong>Avis :</strong> {report.opinion === 'pending' ? 'à renseigner' : opinions[report.opinion]}</p>
      {report.comment && <p><strong>Commentaire :</strong> {report.comment}</p>}
      {report.validated_by && report.validated_at && <small>Validé par {report.validated_by} le {new Date(report.validated_at).toLocaleDateString('fr-FR')}</small>}
    </div>}
    {report && (changed ? <small className="muted">Enregistre tes modifications avant de télécharger le PDF.</small>
      : <a className="outline" href={`${API}${path}/pdf`} download><Download size={15}/> Télécharger le PDF</a>)}
  </section>
}
