import { FormEvent, useEffect, useState } from 'react'
import { Activity, ChevronRight, LogOut, UserPlus } from 'lucide-react'
import { json, request } from './api'

export type Account = { id: string; role: 'admin' | 'doctor'; username: string; display_name: string }
export type Doctor = Account & { folder_count: number }
export type AdminView = Doctor | 'unassigned'

export function Topbar({account, onLogout}: {account?: Account; onLogout?: () => void}) {
  return <header className="topbar">
    <div className="wordmark"><span className="brand-icon"><Activity size={21}/></span><span>PulmoGuard</span></div>
    {account && <div className="account-bar">
      <span className="workspace-tag">{account.display_name} · {account.role === 'admin' ? 'Administration' : 'Médecin'}</span>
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

export function AdminHome({account, onLogout, open}: {account: Account; onLogout: () => void; open: (view: AdminView) => void}) {
  const [doctors, setDoctors] = useState<Doctor[] | null>(null)
  const [creating, setCreating] = useState(false)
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
      const doctor = await request<Account>('/admin/doctors', json(values))
      setDoctors(current => [...(current ?? []), { ...doctor, folder_count: 0 }]
        .sort((a, b) => a.display_name.localeCompare(b.display_name, 'fr')))
      setCreating(false)
    } catch (failure) { setError((failure as Error).message) }
    finally { setPending(false) }
  }

  return <div className="application">
    <Topbar account={account} onLogout={onLogout}/>
    <main className="admin-home">
      <header className="nav-heading">
        <h1>Comptes médecins</h1>
        <button className="primary" onClick={() => setCreating(true)}><UserPlus size={17}/> Ajouter un médecin</button>
      </header>
      {error && <p className="error" role="alert">{error}</p>}
      {creating && <form className="patient-form account-card" onSubmit={createDoctor}>
        <h2>Nouveau compte médecin</h2>
        <label>Nom affiché<input name="display_name" required maxLength={100}/></label>
        <label>Identifiant<input name="username" required minLength={3} maxLength={80} autoComplete="off"/></label>
        <label>Mot de passe initial<input name="password" type="password" required minLength={12} maxLength={128} autoComplete="new-password"/></label>
        <div className="patient-actions">
          <button className="primary" disabled={pending}>Créer le compte</button>
          <button type="button" className="outline" disabled={pending} onClick={() => { setCreating(false); setError('') }}>Annuler</button>
        </div>
      </form>}
      <div className="admin-list">
        {doctors?.map(doctor => <button key={doctor.id} className="admin-doctor" onClick={() => open(doctor)}>
          <span><strong>{doctor.display_name}</strong><small>{doctor.username}</small></span>
          <span>{doctor.folder_count} dossier{doctor.folder_count === 1 ? '' : 's'}</span><ChevronRight size={17}/>
        </button>)}
        {doctors?.length === 0 && <p className="muted">Aucun compte médecin.</p>}
        {doctors === null && !error && <p className="muted" role="status">Chargement des comptes…</p>}
      </div>
      <button className="outline" onClick={() => open('unassigned')}>Dossiers à attribuer <ChevronRight size={16}/></button>
    </main>
  </div>
}
