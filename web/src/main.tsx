import React, { FormEvent, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, ArrowUp, BookOpen, ChevronRight, FileImage, FolderPlus, ImageIcon, LoaderCircle, MessageSquare, Plus, ScanLine, Search, X } from 'lucide-react'
import './styles.css'

const API = import.meta.env.DEV ? '/api' : ''
type Folder = { id: string; first_name: string; last_name: string; date_of_birth: string }
type Thread = { id: string }
type DemoCase = { id: string; label: string }
type Source = { id: string; title: string; doc_id: string; page: number; citation?: string; text: string }
type Block = { type: string; text: string; exam_id?: string; image?: string; sources?: Source[] }
type Message = { id: number; role: 'user' | 'assistant'; content: string; details: { blocks?: Block[] } }
type Output = { status: string; model?: string; score?: number; threshold?: number; label?: string; mask_state?: string; surface_pct?: number; raw_surface_pct?: number; gate_status?: string }
type Exam = { id: string; filename: string; status: string; created_at: string; images: Record<string,string>; outputs: Record<string, Output> }

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, init)
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    throw new Error(typeof error.detail === 'string' ? error.detail : `Requête impossible (${response.status})`)
  }
  return response.json()
}

const json = (body: object): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
const fullname = (folder: Folder) => `${folder.first_name} ${folder.last_name}`
const date = (value: string) => new Date(value.length === 10 ? value + 'T12:00:00' : value).toLocaleDateString('fr-FR')
const num = (value: number | undefined, digits = 2) => value === undefined ? '—' : value.toLocaleString('fr-FR', { maximumFractionDigits: digits })
const labels: Record<string, string> = { original: 'Original', overlay: 'Masque affiché', 'raw-overlay': 'Masque brut' }

function App() {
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
  const [uploading, setUploading] = useState(false)
  const [creating, setCreating] = useState(false)
  const [dialog, setDialog] = useState(false)
  const [source, setSource] = useState<Source | null>(null)
  const file = useRef<HTMLInputElement>(null)
  const scope = useRef(0)
  const bottom = useRef<HTMLDivElement>(null)
  const dialogRef = useRef<HTMLDialogElement>(null)
  const selected = exams.find(exam => exam.id === examId)

  useEffect(() => { void request<DemoCase[]>('/demo-cases').then(setCases).catch(() => {}); request<Folder[]>('/folders').then(setFolders).catch(error => setNotice(error.message)) }, [])
  useEffect(() => { if (dialog) dialogRef.current?.showModal(); else dialogRef.current?.close() }, [dialog])
  useEffect(() => { if (pending || messages.length) bottom.current?.scrollIntoView({ block: 'nearest' }) }, [messages.length, pending])

  async function openFolder(folder: Folder) {
    const operation = ++scope.current
    setActive(folder); setThread(null); setExams([]); setMessages([]); setExamId('')
    setText(''); setAllowImage(false); setSource(null); setPending(false); setUploading(false); setImageKind('original'); setNotice('')
    try {
      const [threads, patientExams] = await Promise.all([
        request<Thread[]>(`/folders/${folder.id}/conversations`), request<Exam[]>(`/folders/${folder.id}/exams`),
      ])
      if (scope.current !== operation) return
      const current = threads[0]
      setThread(current ?? null); setExams(patientExams)
      const previouslySelected = window.localStorage.getItem(`pulmoguard:exam:${folder.id}`)
      setExamId(patientExams.find(exam => exam.id === previouslySelected)?.id ?? patientExams[0]?.id ?? '')
      if (current) {
        const list = await request<Message[]>(`/folders/${folder.id}/conversations/${current.id}/messages?limit=100&latest=true`)
        if (scope.current === operation) setMessages(list)
      }
    } catch (error) { if (scope.current === operation) setNotice((error as Error).message) }
  }

  useEffect(() => {
    if (!active || !exams.some(exam => ['queued','running'].includes(exam.status))) return
    const operation = scope.current
    let cancelled = false
    const timer = window.setInterval(() => {
      request<Exam[]>(`/folders/${active.id}/exams`).then(result => {
        if (!cancelled && operation === scope.current) setExams(result)
      }).catch(() => {})
    }, 850)
    return () => { cancelled = true; window.clearInterval(timer) }
  }, [active, exams])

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
    if (!image || !active) return
    const operation = scope.current
    const body = new FormData()
    body.append('file', image)
    setUploading(true); setNotice('')
    try {
      const exam = await request<Exam>(`/folders/${active.id}/exams`, { method: 'POST', body })
      if (scope.current === operation) {
        setExams(current => [exam, ...current.filter(item => item.id !== exam.id)])
        displayExam(exam.id)
      }
    } catch (error) { if (scope.current === operation) setNotice((error as Error).message) }
    finally { if (scope.current === operation) setUploading(false) }
  }

  async function selectDemo(imageId: string) {
    if (!active || !imageId || uploading) return
    const operation = scope.current
    setUploading(true); setNotice('')
    try {
      const exam = await request<Exam>(`/folders/${active.id}/exams/select`, json({ image_id: imageId }))
      if (scope.current === operation) {
        setExams(current => [exam, ...current.filter(item => item.id !== exam.id)])
        displayExam(exam.id)
      }
    } catch (error) { if (scope.current === operation) setNotice((error as Error).message) }
    finally { if (scope.current === operation) setUploading(false) }
  }

  async function send(content: string) {
    if (!active || !thread || pending || !content.trim()) return
    const operation = scope.current
    setPending(true); setNotice(''); setText(''); setAllowImage(false)
    try {
      const result = await request<{ user_message: Message; assistant_message: Message }>(
        `/folders/${active.id}/conversations/${thread.id}/chat`,
        json({ content: content.trim(), exam_id: examId || null, allow_image: allowImage }),
      )
      if (scope.current === operation) setMessages(current => [...current, result.user_message, result.assistant_message].sort((a,b) => a.id-b.id))
    } catch (error) {
      if (scope.current === operation) { setNotice((error as Error).message); setText(content) }
    } finally { if (scope.current === operation) setPending(false) }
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
      <header className="topbar">
        <div className="wordmark"><span className="brand-icon"><Activity size={21} /></span><span>PulmoGuard</span></div>
        <div className="workspace-tag"><span className="online" /> Espace local de recherche</div>
      </header>
      <div className="workspace">
        <aside className="sidebar">
          <div className="nav-heading"><h2>Dossiers</h2><button className="icon-button" title="Nouveau patient" aria-label="Nouveau patient" onClick={() => { setNotice(''); setDialog(true) }}><Plus size={19}/></button></div>
          <label className="search"><Search size={17}/><input placeholder="Rechercher un patient" value={filter} onChange={event => setFilter(event.target.value)}/></label>
          <div className="folder-list">
            {filtered.map(folder => <button key={folder.id} className={`folder ${active?.id === folder.id ? 'selected' : ''}`} onClick={() => void openFolder(folder)}>
              <span className="initials">{(folder.first_name[0] + folder.last_name[0]).toUpperCase()}</span>
              <span><strong>{fullname(folder)}</strong><small>{date(folder.date_of_birth)}</small></span><ChevronRight size={15}/>
            </button>)}
            {!filtered.length && <p className="muted">{filter ? 'Aucun dossier trouvé.' : 'Aucun dossier pour le moment.'}</p>}
          </div>
          <button className="new-folder" onClick={() => { setNotice(''); setDialog(true) }}><FolderPlus size={17}/> Nouveau patient</button>
        </aside>
        <main className="conversation">
          <header className="patient-header">
            <div><h1>{active ? fullname(active) : 'Dossiers patients'}</h1>
            {active && <p>Né(e) le {date(active.date_of_birth)}<span className="middot">·</span>{exams.length} examen{exams.length === 1 ? '' : 's'}</p>}</div>
            {active && <button className="outline upload" onClick={() => file.current?.click()} disabled={uploading}><FileImage size={18}/>{uploading ? 'Import en cours…' : 'Importer un DICOM'}</button>}
            <input ref={file} type="file" accept=".dcm,.dicom,application/dicom" hidden onChange={event => { const image = event.currentTarget.files?.[0]; event.currentTarget.value = ''; void upload(image) }}/>
          </header>
          {notice && !dialog && <div className="error" role="alert">{notice}<button className="icon-button" aria-label="Fermer" onClick={() => setNotice('')}><X size={15}/></button></div>}
          <div className="thread">
            {!active && <div className="empty"><span className="empty-icon"><MessageSquare size={28}/></span><h2>Ouvre un dossier pour commencer</h2><p>Retrouve les examens et les conversations d’un patient au même endroit.</p><button className="primary" onClick={() => setDialog(true)}>Créer un dossier</button></div>}
            {active && !messages.length && <div className="empty"><span className="empty-icon"><ScanLine size={30}/></span><h2>{selected ? 'Analyse de la radiographie' : 'Ajoute une radiographie'}</h2>
              <p>{selected ? 'Consulte les résultats dans le panneau de droite ou pose une question sur l’examen.' : 'Importe un DICOM pour lancer l’analyse ou pose une question sur les documents BTS.'}</p>
              {selected ? <div className="quick-actions"><button onClick={() => void send('Affiche le masque et les surfaces')}>Masque et surfaces</button><button onClick={() => void send('Que dit le guide BTS sur le pneumothorax ?')}>Consulter le BTS</button></div> : <button className="outline" onClick={() => file.current?.click()}><FileImage size={17}/> Choisir un fichier</button>}
            </div>}
            {messages.map(message => <article className={`message ${message.role}`} key={message.id}>
              <span className="message-label">{message.role === 'assistant' ? 'PulmoGuard' : 'Vous'}</span>
              {message.details.blocks?.length ? message.details.blocks.map((block, index) => <div className="block" key={index}>
                {block.type === 'documentary' && <strong className="block-heading"><BookOpen size={16}/> Corpus BTS</strong>}
                {block.type === 'vision' && <strong className="block-heading"><ScanLine size={16}/> Résultats de l’examen</strong>}
                {block.type === 'description' && <strong className="block-heading"><ImageIcon size={16}/> Description vision-langage</strong>}
                <p>{block.text}</p>
                {block.image && block.exam_id && <button className="message-image" aria-label="Afficher le masque dans la visionneuse" onClick={() => displayExam(block.exam_id!, 'overlay')}><img src={API + block.image} alt="Radiographie avec le masque prédit"/></button>}
                {block.sources?.length ? <div className="sources">{block.sources.map(item => <button title={item.title} key={item.id} onClick={() => setSource(item)}>{item.citation ? `[${item.citation}] ` : ''}Page {item.page}</button>)}</div> : null}
              </div>) : <p>{message.content}</p>}
            </article>)}
            {pending && <p className="waiting"><LoaderCircle size={18} className="spin"/> PulmoGuard traite la question…</p>}
            {active && cases.length > 0 && <label className="demo-picker">Jeu de test
              <select aria-label="Exemple du jeu de test" value="" disabled={uploading} onChange={event => void selectDemo(event.target.value)}>
                <option value="">Choisir un exemple</option>
                {cases.map(item => <option key={item.id} value={item.id}>{item.label}</option>)}
              </select>
            </label>}
            <div ref={bottom}/>
          </div>
          {selected && /d[ée]cri|description/i.test(text) && <label className="image-consent">
            <input type="checkbox" checked={allowImage} onChange={event => setAllowImage(event.target.checked)}/>
            Autoriser l’envoi de l’aperçu au serveur Ollama pour cette question
          </label>}
          <form className="composer" onSubmit={event => { event.preventDefault(); void send(text) }}>
            <button type="button" className="icon-button" aria-label="Joindre une radiographie" onClick={() => file.current?.click()} disabled={!active || uploading}><Plus size={20}/></button>
            <input aria-label="Question dans le dossier" placeholder={active ? 'Écrire dans ce dossier…' : 'Sélectionner un dossier…'} value={text} maxLength={8000} disabled={!thread} onChange={event => setText(event.target.value)}/>
            <button className="send" aria-label="Envoyer" disabled={!thread || !text.trim() || pending}><ArrowUp size={20}/></button>
          </form>
        </main>
        <aside className="inspection">
          <header className="inspection-heading"><h2>{source ? 'Document source' : 'Examen actif'}</h2>{source && <button className="icon-button" aria-label="Fermer la source" onClick={() => setSource(null)}><X size={17}/></button>}</header>
          {source ? <div className="source-view"><BookOpen size={24}/><h3>{source.title}</h3><a href={`${API}/documents/${source.doc_id}/pdf#page=${source.page}`} target="_blank" rel="noreferrer">Ouvrir le PDF, page {source.page}</a><p>{source.text}</p></div> :
            selected ? <>
              <label className="exam-selector">Radiographie<select value={selected.id} onChange={event => displayExam(event.target.value)}>{exams.map(exam => <option key={exam.id} value={exam.id}>{exam.filename}</option>)}</select></label>
              <div className="viewer">
                {selected.images[imageKind] || selected.images.original ? <img alt={labels[imageKind]} src={API + (selected.images[imageKind] ?? selected.images.original)}/> : <ImageIcon size={26}/>}
              </div>
              <div className="layers" aria-label="Calques de la radiographie">{Object.keys(labels).filter(kind => selected.images[kind]).map(kind => <button key={kind} aria-pressed={imageKind === kind} onClick={() => setImageKind(kind)}>{labels[kind]}</button>)}</div>
              <div className="readings">
                <Result title="Classification" model="V8" output={selected.outputs.classification} value={num(selected.outputs.classification?.score, 3)} subtitle={selected.outputs.classification?.label === 'positive' ? 'Classe prédite positive' : 'Classe prédite négative'}/>
                <Result title="Segmentation" model="U-Net V9" output={selected.outputs.segmentation} value={num(selected.outputs.segmentation?.surface_pct) + ' %'} subtitle={selected.outputs.segmentation?.mask_state === 'mask_suppressed' ? 'Masque retiré par le filtre' : selected.outputs.segmentation?.mask_state === 'mask_empty' ? 'Masque vide' : 'Surface du masque affiché'}/>
                <Result title="Régression" model="V7b_ft" output={selected.outputs.regression} value={num(selected.outputs.regression?.surface_pct) + ' %'} subtitle="Estimation de la surface de l’image"/>
              </div>
              {selected.status === 'partial' && <button className="outline" onClick={() => void retry()}>Relancer les sorties manquantes</button>}
            </> : <div className="inspection-empty"><ImageIcon size={25}/><p>Aucune radiographie sélectionnée.</p></div>}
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
    </div>
  )
}

function Result({title, model, output, value, subtitle}: {title: string; model: string; output: Output | undefined; value: string; subtitle: string}) {
  return <div className="reading"><div><strong>{title}</strong><small>{output?.model ?? model}</small></div>
    {output?.status === 'ok' ? <div className="reading-value"><strong>{value}</strong><small>{subtitle}</small></div>
      : <span className="waiting">{output?.status === 'unavailable' ? 'Indisponible' : output?.status === 'running' ? 'En cours…' : 'En attente'}</span>}
  </div>
}

createRoot(document.getElementById('root')!).render(<App/>)
