import React, { FormEvent, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ArrowLeft, ArrowUp, BookOpen, ChevronRight, FileImage, FolderPlus, ImageIcon, LoaderCircle, MessageSquare, Plus, ScanLine, Search, Trash2, X } from 'lucide-react'
import { API, json, request, RequestError } from './api'
import { AdminHome, LoginScreen, Topbar } from './accounts'
import type { Account, AdminView, Doctor } from './accounts'
import './styles.css'

type Folder = { id: string; first_name: string; last_name: string; date_of_birth: string }
type Thread = { id: string }
type DemoCase = { id: string; label: string }
type Source = { id: string; title: string; doc_id: string; page: number; citation?: string; text: string; section?: string }
type Block = { type: string; text: string; exam_id?: string; image?: string; sources?: Source[]; passages?: Source[] }
type Message = { id: number; role: 'user' | 'assistant'; content: string; details: { blocks?: Block[]; kind?: 'exam_attachment'; exam_id?: string } }
type Output = { status: string; model?: string; score?: number; threshold?: number; label?: string; mask_state?: string; surface_pct?: number; raw_surface_pct?: number; gate_status?: string }
type Exam = { id: string; filename: string; status: string; created_at: string; images: Record<string,string>; outputs: Record<string, Output> }
type AttachedExam = Exam & { attachment: Message }

const fullname = (folder: Folder) => `${folder.first_name} ${folder.last_name}`
const date = (value: string) => new Date(value.length === 10 ? value + 'T12:00:00' : value).toLocaleDateString('fr-FR')
const num = (value: number | undefined, digits = 2) => value === undefined ? '—' : value.toLocaleString('fr-FR', { maximumFractionDigits: digits })
const labels: Record<string, string> = { original: 'Original', overlay: 'Masque affiché' }
const classificationLabels: Record<string, string> = { positive: 'Positif', negative: 'Négatif' }
const examStatus: Record<string, string> = { queued: 'En attente', running: 'Analyse en cours', complete: 'Résultats disponibles', partial: 'Résultats partiels' }
const threadPath = (folderId: string, threadId: string) => `/folders/${folderId}/conversations/${threadId}`

function App({account, onLogout, adminView, onBack}: {
  account: Account; onLogout: () => void; adminView: AdminView | null; onBack: () => void
}) {
  const readOnly = account.role === 'admin'
  const unassigned = adminView === 'unassigned'
  const foldersPath = unassigned ? '/admin/unassigned-folders' : adminView ? `/admin/doctors/${adminView.id}/folders` : '/folders'
  const [doctors, setDoctors] = useState<Doctor[]>([])
  const [assignee, setAssignee] = useState('')
  const [assigning, setAssigning] = useState(false)
  const [moreFolders, setMoreFolders] = useState(false)
  const [folderPage, setFolderPage] = useState(0)
  const [loadingFolders, setLoadingFolders] = useState(false)
  const [moreHistory, setMoreHistory] = useState(false)
  const [loadingHistory, setLoadingHistory] = useState(false)
  const [cases, setCases] = useState<DemoCase[]>([])
  const [folders, setFolders] = useState<Folder[]>([])
  const [active, setActive] = useState<Folder | null>(null)
  const [thread, setThread] = useState<Thread | null>(null)
  const [messages, setMessages] = useState<Message[]>([])
  const [exams, setExams] = useState<Exam[]>([])
  const [examId, setExamId] = useState('')
  const [imageKind, setImageKind] = useState('original')
  const [filter, setFilter] = useState('')
  const [text, setText] = useState('')
  const [notice, setNotice] = useState('')
  const [allowImage, setAllowImage] = useState(false)
  const [pending, setPending] = useState(false)
  const [pendingText, setPendingText] = useState('')
  const [deleteTarget, setDeleteTarget] = useState<Folder | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [creating, setCreating] = useState(false)
  const [dialog, setDialog] = useState(false)
  const [source, setSource] = useState<Source | null>(null)
  const file = useRef<HTMLInputElement>(null)
  const scope = useRef(0)
  const bottom = useRef<HTMLDivElement>(null)
  const dialogRef = useRef<HTMLDialogElement>(null)
  const deleteDialogRef = useRef<HTMLDialogElement>(null)
  const selected = exams.find(exam => exam.id === examId)

  useEffect(() => {
    if (!readOnly) void request<DemoCase[]>('/demo-cases').then(setCases).catch(() => {})
    if (unassigned) void request<Doctor[]>('/admin/doctors').then(setDoctors).catch(error => setNotice(error.message))
    void loadFolders(0)
  }, [foldersPath])
  async function loadFolders(offset: number) {
    setLoadingFolders(true)
    try {
      const rows = await request<Folder[]>(foldersPath + (unassigned ? '' : `?limit=50&offset=${offset}`))
      setFolders(current => offset ? [...current, ...rows.filter(row => !current.some(folder => folder.id === row.id))] : rows)
      setFolderPage(offset + rows.length)
      setMoreFolders(!unassigned && rows.length === 50)
    } catch (error) { setNotice((error as Error).message) }
    finally { setLoadingFolders(false) }
  }
  useEffect(() => { if (dialog) dialogRef.current?.showModal(); else dialogRef.current?.close() }, [dialog])
  useEffect(() => { if (deleteTarget) deleteDialogRef.current?.showModal(); else deleteDialogRef.current?.close() }, [deleteTarget])
  const lastMessageId = messages.at(-1)?.id
  useEffect(() => { if (pending || lastMessageId) bottom.current?.scrollIntoView({ block: 'nearest' }) }, [lastMessageId, pending])

  async function openFolder(folder: Folder) {
    const operation = ++scope.current
    setAssignee(''); setMoreHistory(false); setLoadingHistory(false)
    setActive(folder); setThread(null); setExams([]); setMessages([]); setExamId('')
    setText(''); setAllowImage(false); setSource(null); setPending(false); setPendingText(''); setUploading(false); setImageKind('original'); setNotice('')
    try {
      const threads = await request<Thread[]>(`/folders/${folder.id}/conversations`)
      if (scope.current !== operation) return
      const current = threads[0]
      const path = current && threadPath(folder.id, current.id)
      const [attached, history] = await Promise.all([
        readOnly ? request<Exam[]>(`/folders/${folder.id}/exams`)
          : path ? request<Exam[]>(path + '/exams') : Promise.resolve([]),
        path ? request<Message[]>(path + '/messages?limit=100&latest=true') : Promise.resolve([]),
      ])
      if (scope.current !== operation) return
      setThread(current ?? null); setExams(attached); setMessages(history); setMoreHistory(history.length === 100)
      const previouslySelected = window.localStorage.getItem(`pulmoguard:exam:${folder.id}`)
      setExamId(attached.find(exam => exam.id === previouslySelected)?.id ?? attached.at(-1)?.id ?? '')
    } catch (error) { if (scope.current === operation) setNotice((error as Error).message) }
  }

  async function loadHistory() {
    if (!active || !thread || !messages.length || loadingHistory) return
    const operation = scope.current
    setLoadingHistory(true)
    try {
      const rows = await request<Message[]>(threadPath(active.id, thread.id) + `/messages?limit=100&latest=true&before_id=${messages[0].id}`)
      if (scope.current === operation) {
        setMessages(current => [...rows, ...current])
        setMoreHistory(rows.length === 100)
      }
    } catch (error) { if (scope.current === operation) setNotice((error as Error).message) }
    finally { if (scope.current === operation) setLoadingHistory(false) }
  }

  async function assignFolder(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!unassigned || !active || !assignee || assigning) return
    const id = active.id
    const operation = scope.current
    setAssigning(true); setNotice('')
    try {
      await request(`/admin/unassigned-folders/${id}`, { ...json({ doctor_id: assignee }), method: 'PATCH' })
      setFolders(current => current.filter(folder => folder.id !== id))
      if (scope.current === operation) {
        scope.current++
        setActive(null); setThread(null); setMessages([]); setExams([]); setExamId(''); setSource(null)
      }
    } catch (error) { setNotice((error as Error).message) }
    finally { setAssigning(false) }
  }

  useEffect(() => {
    if (readOnly || !active || !thread || !exams.some(exam => ['queued','running'].includes(exam.status))) return
    const operation = scope.current
    let cancelled = false
    const poll = () => {
      request<Exam[]>(threadPath(active.id, thread.id) + '/exams', { signal: AbortSignal.timeout(4_000) }).then(result => {
        if (!cancelled && operation === scope.current) setExams(result)
      }).catch(() => { if (!cancelled) timer = window.setTimeout(poll, 850) })
    }
    let timer = window.setTimeout(poll, 850)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [active, thread, exams])

  async function createFolder(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = new FormData(event.currentTarget)
    const payload = { first_name: String(form.get('first_name')).trim(), last_name: String(form.get('last_name')).trim(), date_of_birth: String(form.get('date_of_birth')) }
    setCreating(true); setNotice('')
    try {
      const result = await request<{ folder_id: string }>('/folders', json(payload))
      const folder = { id: result.folder_id, ...payload }
      setFolders(previous => [folder, ...previous]); setDialog(false)
      await openFolder(folder)
    } catch (error) { setNotice((error as Error).message) }
    finally { setCreating(false) }
  }

  async function upload(image?: File) {
    if (!image || !thread) return
    const body = new FormData()
    body.append('file', image)
    body.append('conversation_id', thread.id)
    await attachExam('', { method: 'POST', body })
  }

  async function selectDemo(imageId: string) {
    if (!imageId || !thread) return
    await attachExam('/select', json({ image_id: imageId, conversation_id: thread.id }))
  }

  async function attachExam(suffix: string, init: RequestInit) {
    if (!active || uploading) return
    const operation = scope.current
    setUploading(true); setNotice('')
    try {
      const { attachment, ...exam } = await request<AttachedExam>(`/folders/${active.id}/exams${suffix}`, init)
      if (scope.current === operation) {
        setExams(current => current.some(item => item.id === exam.id)
          ? current.map(item => item.id === exam.id ? exam : item) : [...current, exam])
        setMessages(current => current.some(item => item.id === attachment.id)
          ? current : [...current, attachment].sort((a, b) => a.id - b.id))
        displayExam(exam.id)
      }
    } catch (error) { if (scope.current === operation) setNotice((error as Error).message) }
    finally { if (scope.current === operation) setUploading(false) }
  }

  async function send(content: string) {
    if (!active || !thread || pending || !content.trim()) return
    const operation = scope.current
    setPending(true); setPendingText(content.trim()); setNotice(''); setText(''); setAllowImage(false)
    try {
      const result = await request<{ user_message: Message; assistant_message: Message }>(
        `/folders/${active.id}/conversations/${thread.id}/chat`,
        { ...json({ content: content.trim(), exam_id: examId || null, allow_image: allowImage }), signal: AbortSignal.timeout(105_000) },
      )
      if (scope.current === operation) setMessages(current => [...current, result.user_message, result.assistant_message].sort((a,b) => a.id-b.id))
    } catch (error) {
      if (scope.current === operation) {
        setNotice(error instanceof DOMException && error.name === 'TimeoutError'
          ? 'Le délai de réponse a été dépassé. L’historique a été actualisé.'
          : (error as Error).message)
        try {
          const saved = await request<Message[]>(`/folders/${active.id}/conversations/${thread.id}/messages?limit=100&latest=true`, { signal: AbortSignal.timeout(4_000) })
          if (scope.current === operation) {
            setMessages(saved)
            if (!saved.some(message => message.id > (messages.at(-1)?.id ?? 0) && message.role === 'user' && message.content === content.trim())) setText(content)
          }
        } catch { if (scope.current === operation) setText(content) }
      }
    } finally { if (scope.current === operation) { setPending(false); setPendingText('') } }
  }

  async function confirmDelete(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!deleteTarget || deleting) return
    const folder = deleteTarget
    setDeleting(true); setNotice('')
    try {
      const result = await request<{ files_removed: boolean }>(`/folders/${folder.id}`, { method: 'DELETE' })
      setFolders(current => current.filter(item => item.id !== folder.id))
      window.localStorage.removeItem(`pulmoguard:exam:${folder.id}`)
      if (active?.id === folder.id) {
        scope.current++
        setActive(null); setThread(null); setMessages([]); setExams([]); setExamId('')
        setText(''); setPending(false); setPendingText(''); setUploading(false); setSource(null)
      }
      setDeleteTarget(null)
      if (!result.files_removed) setNotice('Le dossier est supprimé. Certains fichiers locaux n’ont pas pu être effacés.')
    } catch (error) { setNotice((error as Error).message) }
    finally { setDeleting(false) }
  }

  async function retry() {
    if (!active || !selected) return
    const operation = scope.current
    try {
      const result = await request<Exam>(`/folders/${active.id}/exams/${selected.id}/retry`, {method: 'POST'})
      if (scope.current === operation) setExams(current => current.map(exam => exam.id === result.id ? result : exam))
    } catch (error) { if (scope.current === operation) setNotice((error as Error).message) }
  }

  function displayExam(id: string, kind = 'original') {
    setExamId(id); setImageKind(kind); setSource(null)
    if (active) window.localStorage.setItem(`pulmoguard:exam:${active.id}`, id)
  }

  const filtered = folders.filter(folder => fullname(folder).toLowerCase().includes(filter.toLowerCase().trim()))
  return (
    <div className="application">
      <Topbar account={account} onLogout={onLogout}/>
      <div className="workspace">
        <aside className="sidebar">
          {readOnly && <button className="outline admin-back" onClick={onBack}><ArrowLeft size={16}/> Comptes médecins</button>}
          <div className="nav-heading"><h2>{unassigned ? 'Dossiers à attribuer' : adminView ? adminView.display_name : 'Dossiers'}</h2>{!readOnly && <button className="icon-button" title="Nouveau patient" aria-label="Nouveau patient" onClick={() => { setNotice(''); setDialog(true) }}><Plus size={19}/></button>}</div>
          <label className="search"><Search size={17}/><input placeholder="Rechercher un patient" value={filter} onChange={event => setFilter(event.target.value)}/></label>
          <div className="folder-list">
            {filtered.map(folder => <button key={folder.id} className={`folder ${active?.id === folder.id ? 'selected' : ''}`} onClick={() => void openFolder(folder)}>
              <span className="initials">{(folder.first_name[0] + folder.last_name[0]).toUpperCase()}</span>
              <span><strong>{fullname(folder)}</strong><small>{date(folder.date_of_birth)}</small></span><ChevronRight size={15}/>
            </button>)}
            {!filtered.length && <p className="muted">{filter ? 'Aucun dossier trouvé.' : 'Aucun dossier pour le moment.'}</p>}
          </div>
          {moreFolders && <button className="outline more-folders" disabled={loadingFolders} onClick={() => void loadFolders(folderPage)}>Afficher plus de dossiers</button>}
          {!readOnly && <button className="new-folder" onClick={() => { setNotice(''); setDialog(true) }}><FolderPlus size={17}/> Nouveau patient</button>}
        </aside>
        <main className="conversation">
          <header className="patient-header">
            <div><h1>{active ? fullname(active) : 'Dossiers patients'}</h1>
            {active && <p>Né(e) le {date(active.date_of_birth)}<span className="middot">·</span>{exams.length} examen{exams.length === 1 ? '' : 's'}</p>}</div>
            {active && !readOnly && <div className="patient-actions"><button className="outline upload" onClick={() => file.current?.click()} disabled={!thread || uploading}><FileImage size={18}/>{uploading ? 'Envoi en cours…' : 'Envoyer un DICOM'}</button><button className="icon-button danger-icon" aria-label="Supprimer le dossier" title="Supprimer le dossier" onClick={() => { setNotice(''); setDeleteTarget(active) }}><Trash2 size={17}/></button></div>}
            {unassigned && active && <form className="assignment-form" onSubmit={assignFolder}>
              <select aria-label="Médecin à qui attribuer le dossier" required value={assignee} onChange={event => setAssignee(event.target.value)}>
                <option value="">Choisir un médecin</option>
                {doctors.map(doctor => <option key={doctor.id} value={doctor.id}>{doctor.display_name}</option>)}
              </select>
              <button className="outline" disabled={!assignee || assigning}>Attribuer</button>
            </form>}
            {!readOnly && <input ref={file} type="file" accept=".dcm,.dicom,application/dicom" hidden onChange={event => { const image = event.currentTarget.files?.[0]; event.currentTarget.value = ''; void upload(image) }}/>}
          </header>
          {notice && !dialog && !deleteTarget && <div className="error" role="alert">{notice}<button className="icon-button" aria-label="Fermer" onClick={() => setNotice('')}><X size={15}/></button></div>}
          <div className="thread">
            {readOnly && (!active || !messages.length) && <div className="empty"><span className="empty-icon"><MessageSquare size={28}/></span><h2>{active ? 'Aucun message dans ce dossier' : 'Sélectionne un dossier'}</h2></div>}
            {!readOnly && !active && <div className="empty"><span className="empty-icon"><MessageSquare size={28}/></span><h2>Ouvre un dossier pour commencer</h2><p>Retrouve les examens et les conversations d’un patient au même endroit.</p><button className="primary" onClick={() => setDialog(true)}>Créer un dossier</button></div>}
            {!readOnly && active && !messages.length && !pendingText && <div className="empty"><span className="empty-icon"><ScanLine size={30}/></span><h2>{selected ? 'Analyse de la radiographie' : 'Ajoute une radiographie'}</h2>
              <p>{selected ? 'Consulte les résultats dans le panneau de droite ou pose une question sur l’examen.' : 'Importe un DICOM pour lancer l’analyse ou pose une question sur les documents BTS.'}</p>
              {selected ? <div className="quick-actions"><button onClick={() => void send('Affiche le masque et les surfaces')}>Masque et surfaces</button><button onClick={() => void send('Que dit le guide BTS sur le pneumothorax ?')}>Consulter le BTS</button></div> : <button className="outline" onClick={() => file.current?.click()}><FileImage size={17}/> Choisir un fichier</button>}
            </div>}
            {moreHistory && <button className="outline history-button" disabled={loadingHistory} onClick={() => void loadHistory()}>Afficher les messages précédents</button>}
            {messages.map(message => {
              const attached = message.details.kind === 'exam_attachment' ? exams.find(exam => exam.id === message.details.exam_id) : undefined
              return <article className={`message ${message.role}`} key={message.id}>
              <span className="message-label">{message.role === 'assistant' ? 'PulmoGuard' : readOnly ? 'Médecin' : 'Vous'}</span>
              {attached ? <button className="exam-attachment" onClick={() => displayExam(attached.id)} aria-label={`Voir les résultats de ${message.content}`}>
                {attached.images.original && <img src={API + attached.images.original} alt="Radiographie envoyée" loading="lazy"/>}
                <span className="attachment-caption"><FileImage size={16}/><span><strong>{message.content}</strong><small>{examStatus[attached.status] ?? 'Radiographie envoyée'}</small></span><ChevronRight size={15}/></span>
              </button> : message.details.blocks?.length ? message.details.blocks.map((block, index) => <div className="block" key={index}>
                {block.type === 'documentary' && <strong className="block-heading"><BookOpen size={16}/> Corpus BTS</strong>}
                {block.type === 'vision' && <strong className="block-heading"><ScanLine size={16}/> Résultats de l’examen</strong>}
                {block.type === 'description' && <strong className="block-heading"><ImageIcon size={16}/> Description vision-langage</strong>}
                <p>{block.text}</p>
                {block.image && block.exam_id && <button className="message-image" aria-label="Afficher le masque dans la visionneuse" onClick={() => displayExam(block.exam_id!, 'overlay')}><img src={API + block.image} alt="Radiographie avec le masque prédit"/></button>}
                {block.sources?.length ? <div className="sources">{block.sources.map(item => <button title={item.title} key={item.id} onClick={() => setSource(item)}>{item.citation ? `[${item.citation}] ` : ''}Page {item.page}</button>)}</div> : null}
                {block.passages?.length ? <details className="evidence">
                  <summary>Extraits du BTS ({block.passages.length})</summary>
                  {block.passages.map(passage => <blockquote key={passage.id}>
                    <button className="source-reference" onClick={() => setSource(passage)}>
                      [{passage.citation}] Page {passage.page}{passage.section && passage.section !== 'Document' ? ` · ${passage.section}` : ''}
                    </button>
                    <p>{passage.text}</p>
                  </blockquote>)}
                </details> : null}
              </div>) : <p>{message.content}</p>}
              </article>
            })}
            {uploading && <article className="message user"><span className="message-label">Vous</span><p className="waiting"><LoaderCircle size={16} className="spin"/> Envoi de la radiographie…</p></article>}
            {pendingText && <article className="message user"><span className="message-label">Vous</span><p>{pendingText}</p></article>}
            {pending && <p className="waiting"><LoaderCircle size={18} className="spin"/> PulmoGuard traite la question…</p>}
            {active && cases.length > 0 && <label className="demo-picker">Jeu de test
              <select aria-label="Exemple du jeu de test" value="" disabled={!thread || uploading} onChange={event => void selectDemo(event.target.value)}>
                <option value="">Choisir un exemple</option>
                {cases.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
              </select>
            </label>}
            <div ref={bottom}/>
          </div>
          {!readOnly && selected && /d[ée]cri|description/i.test(text) && <label className="image-consent">
            <input type="checkbox" checked={allowImage} onChange={event => setAllowImage(event.target.checked)}/>
            Autoriser l’envoi de l’aperçu au serveur Ollama pour cette question
          </label>}
          {!readOnly && <form className="composer" onSubmit={event => { event.preventDefault(); void send(text) }}>
            <button type="button" className="icon-button" aria-label="Joindre une radiographie" onClick={() => file.current?.click()} disabled={!thread || uploading}><Plus size={20}/></button>
            <input aria-label="Question dans le dossier" placeholder={active ? 'Écrire dans ce dossier…' : 'Sélectionner un dossier…'} value={text} maxLength={8000} disabled={!thread} onChange={event => setText(event.target.value)}/>
            <button className="send" aria-label="Envoyer" disabled={!thread || !text.trim() || pending}><ArrowUp size={20}/></button>
          </form>}
        </main>
        <aside className="inspection">
          <header className="inspection-heading"><h2>{source ? 'Document source' : readOnly ? 'Radiographies du dossier' : 'Radiographies de la discussion'}</h2>{source && <button className="icon-button" aria-label="Fermer la source" onClick={() => setSource(null)}><X size={17}/></button>}</header>
          {exams.length > 0 && <div className="exam-strip" aria-label="Radiographies envoyées">
            {exams.map((exam, index) => <button key={exam.id} className="exam-thumb" title={exam.filename}
              aria-label={`Radio ${index + 1}, ${exam.filename}`} aria-pressed={!source && selected?.id === exam.id} onClick={() => displayExam(exam.id)}>
              {exam.images.original ? <img src={API + exam.images.original} alt="" loading="lazy"/> : <ImageIcon size={22}/>}
              <span>Radio {index + 1}</span>
            </button>)}
          </div>}
          {source ? <div className="source-view"><BookOpen size={24}/><h3>{source.title}</h3><a href={`${API}/documents/${source.doc_id}/pdf#page=${source.page}`} target="_blank" rel="noreferrer">Ouvrir le PDF, page {source.page}</a><p>{source.text}</p></div> :
            selected ? <>
              <div className="exam-caption"><strong title={selected.filename}>{selected.filename}</strong><small aria-live="polite">{examStatus[selected.status]}</small></div>
              <div className="viewer">
                {selected.images[imageKind] || selected.images.original ? <img alt={labels[imageKind]} src={API + (selected.images[imageKind] ?? selected.images.original)}/> : <ImageIcon size={26}/>}
              </div>
              <div className="layers" aria-label="Calques de la radiographie">{Object.keys(labels).filter(kind => selected.images[kind]).map(kind => <button key={kind} aria-pressed={imageKind === kind} onClick={() => setImageKind(kind)}>{labels[kind]}</button>)}</div>
              <div className="readings">
                <Result title="Classification" model="V8" output={selected.outputs.classification}
                  value={classificationLabels[selected.outputs.classification?.label ?? ''] ?? '—'}
                  subtitle={`Score V8 · ${num(selected.outputs.classification?.score, 3)}`}/>
                <Result title="Segmentation" model="U-Net V9" output={selected.outputs.segmentation} value={num(selected.outputs.segmentation?.surface_pct) + ' %'} subtitle={selected.outputs.segmentation?.mask_state === 'mask_suppressed' ? 'Masque retiré par le filtre' : selected.outputs.segmentation?.mask_state === 'mask_empty' ? 'Masque vide' : 'Surface du masque affiché'}/>
                <Result title="Régression" model="V7b_ft" output={selected.outputs.regression} value={num(selected.outputs.regression?.surface_pct) + ' %'} subtitle="Estimation de la surface de l’image"/>
              </div>
              {!readOnly && selected.status === 'partial' && <button className="outline" onClick={() => void retry()}>Relancer les sorties manquantes</button>}
            </> : <div className="inspection-empty"><ImageIcon size={25}/><p>Aucune radiographie envoyée dans cette discussion.</p></div>}
        </aside>
      </div>
      <dialog ref={dialogRef} onClose={() => setDialog(false)}>
        <form onSubmit={createFolder} className="patient-form">
          <div className="nav-heading"><h2>Nouveau patient</h2><button type="button" className="icon-button" aria-label="Fermer" onClick={() => setDialog(false)}><X size={20}/></button></div>
          {notice && <p className="error" role="alert">{notice}</p>}
          <label>Prénom<input name="first_name" autoComplete="off" required maxLength={100}/></label>
          <label>Nom<input name="last_name" autoComplete="off" required maxLength={100}/></label>
          <label>Date de naissance<input name="date_of_birth" type="date" required/></label>
          <button className="primary" disabled={creating}>{creating ? 'Création…' : 'Créer et ouvrir la discussion'}</button>
        </form>
      </dialog>
      <dialog ref={deleteDialogRef} onClose={() => { if (!deleting) setDeleteTarget(null) }} onCancel={event => { if (deleting) event.preventDefault() }}>
        <form onSubmit={confirmDelete} className="patient-form">
          <h2>Supprimer ce dossier ?</h2>
          {deleteTarget && <p>Le dossier <strong>{fullname(deleteTarget)}</strong>, sa discussion, ses radiographies et ses résultats seront supprimés de PulmoGuard.</p>}
          {notice && <p className="error" role="alert">{notice}</p>}
          <div className="patient-actions">
            <button type="button" className="outline" disabled={deleting} onClick={() => { setNotice(''); setDeleteTarget(null) }}>Annuler</button>
            <button type="submit" className="danger-button" disabled={deleting}>{deleting ? 'Suppression…' : 'Supprimer définitivement'}</button>
          </div>
        </form>
      </dialog>
    </div>
  )
}

function Result({title, model, output, value, subtitle}: {title: string; model: string; output: Output | undefined; value: string; subtitle: string}) {
  return <div className="reading"><div><strong>{title}</strong><small>{output?.model ?? model}</small></div>
    {output?.status === 'ok' ? <div className="reading-value"><strong>{value}</strong><small>{subtitle}</small></div>
      : <span className="waiting">{output?.status === 'unavailable' ? 'Indisponible' : output?.status === 'running' ? 'En cours…' : 'En attente'}</span>}
  </div>
}

function SessionRoot() {
  const [account, setAccount] = useState<Account | null>(null)
  const [adminView, setAdminView] = useState<AdminView | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  function clearSession() { setAccount(null); setAdminView(null); setError('') }
  async function checkSession() {
    setError(''); setLoading(true)
    try { setAccount(await request<Account>('/auth/me')) }
    catch (failure) {
      if (!(failure instanceof RequestError && failure.status === 401)) setError((failure as Error).message)
    } finally { setLoading(false) }
  }
  useEffect(() => {
    void checkSession()
    window.addEventListener('pulmoguard:session-expired', clearSession)
    return () => window.removeEventListener('pulmoguard:session-expired', clearSession)
  }, [])

  async function logout() {
    try { await request('/auth/logout', { method: 'POST' }); clearSession() }
    catch (failure) { setError((failure as Error).message) }
  }

  if (loading) return <><Topbar/><p className="session-status" role="status">Vérification de la session…</p></>
  if (!account && error) return <><Topbar/><div className="session-status"><p role="alert">{error}</p><button className="outline" onClick={() => void checkSession()}>Réessayer</button></div></>
  if (!account) return <LoginScreen onLogin={setAccount}/>
  return <>
    {error && <div className="error" role="alert">{error}<button className="outline" onClick={() => void logout()}>Réessayer la déconnexion</button></div>}
    {account.role === 'admin' && !adminView
      ? <AdminHome account={account} onLogout={logout} open={setAdminView}/>
      : <App key={typeof adminView === 'object' ? adminView?.id ?? account.id : adminView}
             account={account} onLogout={logout} adminView={adminView} onBack={() => setAdminView(null)}/>}
  </>
}

createRoot(document.getElementById('root')!).render(<SessionRoot/>)
