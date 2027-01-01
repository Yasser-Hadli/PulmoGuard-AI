import { FormEvent, useEffect, useState } from 'react'
import { Activity, ArrowLeft, ChevronRight, LogOut, ScrollText, UserPlus, UserRound } from 'lucide-react'
import { json, request } from './api'

export type Account = { id: string; role: 'admin' | 'doctor'; username: string; display_name: string }
export type Doctor = Account & { folder_count: number; active: boolean }
export type AdminView = Doctor | 'unassigned'
type JournalEntry = { id: string; accessed_at: string; action: string; doctor: string | null; patient: string | null; folder_id: string | null }

const actions: Record<string, string> = {
  conversations: 'Ouverture du dossier', messages: 'Lecture des messages', exams: 'Lecture des examens',
  image: 'Lecture des radiographies', report: 'Lecture du compte rendu', folder_assigned: 'Dossier attribué',
  folder_transferred: 'Dossier transféré', doctor_created: 'Compte créé', doctor_disabled: 'Compte désactivé',
  doctor_enabled: 'Compte réactivé', password_reset: 'Mot de passe réinitialisé',
}

export function Topbar({account, onLogout, onAccount}: {account?: Account; onLogout?: () => void; onAccount?: () => void}) {
  return <header className="topbar">
    <div className="wordmark"><span className="brand-icon"><Activity size={21}/></span><span>PulmoGuard</span></div>
    {account && <div className="account-bar">
      <span className="workspace-tag">{account.display_name} · {account.role === 'admin' ? 'Administration' : 'Médecin'}</span>
      <button className="icon-button" aria-label="Mon compte" title="Mon compte" onClick={onAccount}><UserRound size={17}/></button>
      <button className="icon-button" aria-label="Se déconnecter" title="Se déconnecter" onClick={onLogout}><LogOut size={17}/></button>
    </div>}
  </header>
}

export function LoginScreen({onLogin}: {onLogin: (account: Account) => void}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const values = Object.fromEntries(new FormData(event.currentTarget))
    setPending(true); setError('')
    try { onLogin(await request<Account>('/auth/login', json(values))) }
    catch (failure) { setError((failure as Error).message) }
    finally { setPending(false) }
  }

  return <div className="application">
    <Topbar/>
    <main className="login-page">
      <form className="patient-form account-card" onSubmit={submit}>
        <h1>Connexion</h1>
        {error && <p className="error" role="alert">{error}</p>}
        <label>Identifiant<input name="username" autoComplete="username" required maxLength={80}/></label>
        <label>Mot de passe<input name="password" type="password" autoComplete="current-password" required maxLength={128}/></label>
        <button className="primary" disabled={pending}>{pending ? 'Connexion…' : 'Se connecter'}</button>
      </form>
    </main>
  </div>
}

export function AccountPage({account, onLogout, onBack}: {account: Account; onLogout: () => void; onBack: () => void}) {
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [done, setDone] = useState(false)
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const values = Object.fromEntries(new FormData(form))
    setError(''); setDone(false)
    if (values.new_password !== values.confirmation) { setError('Les deux nouveaux mots de passe sont différents.'); return }
    setPending(true)
    try {
      await request('/auth/password', json({ current_password: values.current_password, new_password: values.new_password }))
      form.reset(); setDone(true)
    } catch (failure) { setError((failure as Error).message) }
    finally { setPending(false) }
  }

  return <div className="application">
    <Topbar account={account} onLogout={onLogout} onAccount={onBack}/>
    <main className="admin-home">
      <button className="outline" onClick={onBack}><ArrowLeft size={16}/> Retour</button>
      <header><h1>Mon compte</h1><p className="muted">{account.display_name}, identifiant {account.username}</p></header>
      <form className="patient-form account-card" onSubmit={submit}>
        <h2>Changer le mot de passe</h2>
        {error && <p className="error" role="alert">{error}</p>}
        {done && <p className="success" role="status">Mot de passe modifié. Les autres sessions de ce compte sont fermées.</p>}
        <label>Mot de passe actuel<input name="current_password" type="password" required maxLength={128} autoComplete="current-password"/></label>
        <label>Nouveau mot de passe (12 caractères minimum)<input name="new_password" type="password" required minLength={12} maxLength={128} autoComplete="new-password"/></label>
        <label>Confirmer le nouveau mot de passe<input name="confirmation" type="password" required minLength={12} maxLength={128} autoComplete="new-password"/></label>
        <button className="primary" disabled={pending}>{pending ? 'Enregistrement…' : 'Enregistrer'}</button>
      </form>
    </main>
  </div>
}

export function JournalPage({account, onLogout, onAccount, onBack}: {account: Account; onLogout: () => void; onAccount: () => void; onBack: () => void}) {
  const [entries, setEntries] = useState<JournalEntry[] | null>(null)
  const [doctors, setDoctors] = useState<Doctor[]>([])
  const [doctor, setDoctor] = useState('')
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const [more, setMore] = useState(false)
  const [error, setError] = useState('')
  const size = 50
  const path = (offset: number) => {
    const query = new URLSearchParams({ limit: String(size), offset: String(offset) })
    if (doctor) query.set('doctor_id', doctor)
    if (start) query.set('start', start)
    if (end) query.set('end', end)
    return `/admin/journal?${query}`
  }
  useEffect(() => { request<Doctor[]>('/admin/doctors').then(setDoctors).catch(failure => setError(failure.message)) }, [])
  useEffect(() => {
    let current = true
    setError('')
    request<JournalEntry[]>(path(0))
      .then(rows => { if (current) { setEntries(rows); setMore(rows.length === size) } })
      .catch(failure => { if (current) setError(failure.message) })
    return () => { current = false }
  }, [doctor, start, end])
  async function loadMore() {
    try {
      const rows = await request<JournalEntry[]>(path(entries?.length ?? 0))
      setEntries(current => [...(current ?? []), ...rows.filter(row => !current?.some(entry => entry.id === row.id))])
      setMore(rows.length === size)
    } catch (failure) { setError((failure as Error).message) }
  }

  return <div className="application">
    <Topbar account={account} onLogout={onLogout} onAccount={onAccount}/>
    <main className="admin-home">
      <button className="outline" onClick={onBack}><ArrowLeft size={16}/> Comptes médecins</button>
      <header><h1>Journal d’accès</h1><p className="muted">Ce que l’administrateur a consulté ou modifié.</p></header>
      <div className="journal-filters">
        <label>Médecin<select value={doctor} onChange={event => setDoctor(event.target.value)}>
          <option value="">Tous</option>
          {doctors.map(item => <option key={item.id} value={item.id}>{item.display_name}</option>)}
        </select></label>
        <label>Du<input type="date" value={start} max={end || undefined} onChange={event => setStart(event.target.value)}/></label>
        <label>Au<input type="date" value={end} min={start || undefined} onChange={event => setEnd(event.target.value)}/></label>
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      {entries && entries.length > 0 && <div className="table-scroll"><table className="journal">
        <thead><tr><th>Date</th><th>Action</th><th>Médecin</th><th>Dossier</th></tr></thead>
        <tbody>{entries.map(entry => <tr key={entry.id}>
          <td>{new Date(entry.accessed_at).toLocaleString('fr-FR', { dateStyle: 'short', timeStyle: 'short' })}</td>
          <td>{actions[entry.action] ?? entry.action}</td>
          <td>{entry.doctor ?? '—'}</td>
          <td>{entry.patient ?? (entry.folder_id ? 'Dossier supprimé' : '—')}</td>
        </tr>)}</tbody>
      </table></div>}
      {entries?.length === 0 && <p className="muted">Aucune ligne pour ces critères.</p>}
      {entries === null && !error && <p className="muted" role="status">Chargement du journal…</p>}
      {more && <button className="outline" onClick={() => void loadMore()}>Afficher plus de lignes</button>}
    </main>
  </div>
}

export function AdminHome({account, onLogout, onAccount, onJournal, open}: {
  account: Account; onLogout: () => void; onAccount: () => void; onJournal: () => void; open: (view: AdminView) => void
}) {
  const [doctors, setDoctors] = useState<Doctor[] | null>(null)
  const [creating, setCreating] = useState(false)
  const [resetting, setResetting] = useState('')
  const [notice, setNotice] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    request<Doctor[]>('/admin/doctors').then(setDoctors).catch(failure => setError(failure.message))
  }, [])

  async function createDoctor(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const values = Object.fromEntries(new FormData(event.currentTarget))
    setPending(true); setError('')
    try {
      const doctor = await request<Doctor>('/admin/doctors', json(values))
      setDoctors(current => [...(current ?? []), doctor]
        .sort((a, b) => a.display_name.localeCompare(b.display_name, 'fr')))
      setCreating(false)
    } catch (failure) { setError((failure as Error).message) }
    finally { setPending(false) }
  }

  async function setActive(doctor: Doctor) {
    setPending(true); setError(''); setNotice('')
    try {
      await request(`/admin/doctors/${doctor.id}`, { ...json({ active: !doctor.active }), method: 'PATCH' })
      setDoctors(current => current?.map(item => item.id === doctor.id ? { ...item, active: !doctor.active } : item) ?? null)
      setNotice(doctor.active ? `${doctor.display_name} ne peut plus se connecter. Ses dossiers sont conservés.` : `${doctor.display_name} peut de nouveau se connecter.`)
    } catch (failure) { setError((failure as Error).message) }
    finally { setPending(false) }
  }

  async function resetPassword(event: FormEvent<HTMLFormElement>, doctor: Doctor) {
    event.preventDefault()
    const password = new FormData(event.currentTarget).get('password')
    setPending(true); setError(''); setNotice('')
    try {
      await request(`/admin/doctors/${doctor.id}/password`, json({ password }))
      setResetting(''); setNotice(`Mot de passe de ${doctor.display_name} réinitialisé. Ses sessions sont fermées.`)
    } catch (failure) { setError((failure as Error).message) }
    finally { setPending(false) }
  }

  return <div className="application">
    <Topbar account={account} onLogout={onLogout} onAccount={onAccount}/>
    <main className="admin-home">
      <header className="nav-heading">
        <h1>Comptes médecins</h1>
        <button className="primary" onClick={() => setCreating(true)}><UserPlus size={17}/> Ajouter un médecin</button>
      </header>
      {error && <p className="error" role="alert">{error}</p>}
      {notice && <p className="success" role="status">{notice}</p>}
      {creating && <form className="patient-form account-card" onSubmit={createDoctor}>
        <h2>Nouveau compte médecin</h2>
        <label>Nom affiché<input name="display_name" required maxLength={100}/></label>
        <label>Identifiant (sans espace ni accent)<input name="username" required minLength={3} maxLength={80} autoComplete="off"/></label>
        <label>Mot de passe initial<input name="password" type="password" required minLength={12} maxLength={128} autoComplete="new-password"/></label>
        <div className="patient-actions">
          <button className="primary" disabled={pending}>Créer le compte</button>
          <button type="button" className="outline" disabled={pending} onClick={() => { setCreating(false); setError('') }}>Annuler</button>
        </div>
      </form>}
      <div className="admin-list">
        {doctors?.map(doctor => <div key={doctor.id} className={`admin-doctor ${doctor.active ? '' : 'inactive'}`}>
          <button className="doctor-open" onClick={() => open(doctor)}>
            <span><strong>{doctor.display_name}</strong><small>{doctor.username}{doctor.active ? '' : ' · compte désactivé'}</small></span>
            <span>{doctor.folder_count} dossier{doctor.folder_count === 1 ? '' : 's'}</span><ChevronRight size={17}/>
          </button>
          <div className="doctor-actions">
            <button className="outline" disabled={pending} onClick={() => setResetting(resetting === doctor.id ? '' : doctor.id)}>Réinitialiser le mot de passe</button>
            <button className="outline" disabled={pending} onClick={() => void setActive(doctor)}>{doctor.active ? 'Désactiver' : 'Réactiver'}</button>
          </div>
          {resetting === doctor.id && <form className="reset-form" onSubmit={event => void resetPassword(event, doctor)}>
            <label>Nouveau mot de passe pour {doctor.display_name}<input name="password" type="password" required minLength={12} maxLength={128} autoComplete="new-password"/></label>
            <button className="primary" disabled={pending}>Enregistrer</button>
          </form>}
        </div>)}
        {doctors?.length === 0 && <p className="muted">Aucun compte médecin.</p>}
        {doctors === null && !error && <p className="muted" role="status">Chargement des comptes…</p>}
      </div>
      <div className="patient-actions">
        <button className="outline" onClick={() => open('unassigned')}>Dossiers à attribuer <ChevronRight size={16}/></button>
        <button className="outline" onClick={onJournal}><ScrollText size={16}/> Journal d’accès</button>
      </div>
    </main>
  </div>
}
