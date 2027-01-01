"""Accounts and same-origin sessions for the local workspace."""

import argparse
from datetime import date, datetime, time, timedelta, timezone
from getpass import getpass
from hashlib import scrypt, sha256
from hmac import compare_digest
from os import getenv
from secrets import token_bytes, token_urlsafe
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError

from .database import SessionFactory
from .models import Account, AdminAccess, LoginSession, PatientFolder
from .schemas import FolderRead, Name

router = APIRouter()
COOKIE = "pulmoguard_session"
SESSION_SECONDS = 8 * 3600
LOGIN_WINDOW = 60
LOGIN_LIMIT = 8
ADDRESS_LIMIT = 60
_login_attempts: dict[object, list[float]] = {}
_login_lock = Lock()
_password_slots = BoundedSemaphore(2)

Username = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True,
                                           min_length=3, max_length=80, pattern=r"^[a-zA-Z0-9_.@-]+$")]


class Login(BaseModel):
    username: Username
    password: str = Field(min_length=1, max_length=128)


class AccountCreate(Login):
    display_name: Name
    password: str = Field(min_length=12, max_length=128)


class AccountRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    username: str
    display_name: str
    role: Literal["admin", "doctor"]


class DoctorRead(AccountRead):
    active: bool = True
    folder_count: int = 0


class PasswordChange(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=12, max_length=128)


class PasswordReset(BaseModel):
    password: str = Field(min_length=12, max_length=128)


class DoctorUpdate(BaseModel):
    active: bool


class JournalEntry(BaseModel):
    id: UUID
    accessed_at: datetime
    action: str
    doctor: str | None
    folder_id: UUID | None
    patient: str | None


class FolderAssignment(BaseModel):
    doctor_id: UUID


def password_digest(password: str, salt: bytes) -> str:
    with _password_slots:
        digest = scrypt(password.encode(), salt=salt, n=2**17, r=8, p=1, dklen=32, maxmem=192 * 1024**2)
    return digest.hex()


def password_record(password: str) -> str:
    salt = token_bytes(16)
    return salt.hex() + ":" + password_digest(password, salt)


def password_matches(password: str, record: str) -> bool:
    salt, expected = record.split(":")
    return compare_digest(password_digest(password, bytes.fromhex(salt)), expected)


def store_account(data: AccountCreate, role: Literal["admin", "doctor"]) -> AccountRead:
    password_hash = password_record(data.password)
    try:
        with SessionFactory.begin() as session:
            account = Account(username=data.username, display_name=data.display_name,
                              password_hash=password_hash, role=role)
            session.add(account)
            session.flush()
            return AccountRead.model_validate(account)
    except IntegrityError as exc:
        raise HTTPException(409, "Cet identifiant est déjà pris ou le compte admin existe déjà.") from exc


def token_hash(token: str) -> str:
    return sha256(token.encode()).hexdigest()


def current_account(request: Request) -> AccountRead:
    token = request.cookies.get(COOKIE)
    if token:
        with SessionFactory() as session:
            account = session.scalar(
                select(Account).join(LoginSession, LoginSession.account_id == Account.id)
                .where(Account.active, LoginSession.token_hash == token_hash(token), LoginSession.expires_at > datetime.now(timezone.utc))
            )
            if account:
                return AccountRead.model_validate(account)
    raise HTTPException(401, "Connecte-toi pour accéder à PulmoGuard.")


CurrentAccount = Annotated[AccountRead, Depends(current_account)]


def require_doctor(account: CurrentAccount) -> AccountRead:
    if account.role != "doctor":
        raise HTTPException(403, "Cette action est réservée au médecin.")
    return account


def require_admin(account: CurrentAccount) -> AccountRead:
    if account.role != "admin":
        raise HTTPException(403, "Cette action est réservée à l’administrateur.")
    return account


def journal(session, admin_id: UUID, action: str, *, folder_id: UUID | None = None,
            doctor_id: UUID | None = None) -> None:
    session.add(AdminAccess(admin_id=admin_id, action=action, folder_id=folder_id, doctor_id=doctor_id))


def read_action(path: str) -> str:
    """Name what an administrator reads from the path of a folder route."""
    for part, action in (("/images/", "image"), ("/report", "report"), ("/messages", "messages"), ("/exams", "exams")):
        if part in path:
            return action
    return "conversations"


def folder_access(folder_id: UUID, account: CurrentAccount, request: Request) -> AccountRead:
    if account.role == "admin" and request.method != "GET":
        raise HTTPException(403, "L’administrateur consulte les dossiers en lecture seule.")
    with SessionFactory.begin() as session:
        folder = session.get(PatientFolder, folder_id)
        if folder is None or (account.role == "doctor" and folder.owner_id != account.id):
            raise HTTPException(404, "Dossier introuvable")
        if account.role == "admin":
            action = read_action(request.url.path)
            # One consultation loads several resources: keep a single line per action and minute.
            recent = select(AdminAccess.id).where(
                AdminAccess.admin_id == account.id, AdminAccess.folder_id == folder_id, AdminAccess.action == action,
                AdminAccess.accessed_at > datetime.now(timezone.utc) - timedelta(minutes=1),
            ).limit(1)
            if session.scalar(recent) is None:
                journal(session, account.id, action, folder_id=folder_id, doctor_id=folder.owner_id)
    return account


def register_attempt(address: str, username: str, now: float) -> tuple:
    """Count a login attempt before the password check, per account and per address.

    Users behind the same address, such as the Docker gateway, do not lock each other out.
    """
    account_key = (address, username)
    with _login_lock:
        for key, limit in ((account_key, LOGIN_LIMIT), (address, ADDRESS_LIMIT)):
            _login_attempts[key] = [t for t in _login_attempts.get(key, []) if now - t < LOGIN_WINDOW]
            if len(_login_attempts[key]) >= limit:
                raise HTTPException(429, "Trop de tentatives. Réessaie dans une minute.")
        for key in [key for key, times in _login_attempts.items() if not times or now - times[-1] >= LOGIN_WINDOW]:
            del _login_attempts[key]
        for key in (account_key, address):
            _login_attempts.setdefault(key, []).append(now)
    return account_key, address


def forget_attempt(keys: tuple, now: float) -> None:
    with _login_lock:
        for key in keys:
            _login_attempts[key] = [t for t in _login_attempts.get(key, []) if t != now]


@router.post("/auth/login")
def login(data: Login, request: Request, response: Response) -> AccountRead:
    address = request.client.host if request.client else "local"
    now = monotonic()
    keys = register_attempt(address, data.username, now)
    with SessionFactory.begin() as session:
        account = session.scalar(select(Account).where(Account.username == data.username))
        record = account.password_hash if account else "0" * 32 + ":" + "0" * 64
        if not password_matches(data.password, record) or account is None:
            raise HTTPException(401, "Identifiant ou mot de passe incorrect.")
        if not account.active:
            raise HTTPException(403, "Ce compte est désactivé. Contacte l’administrateur.")
        token = token_urlsafe(32)
        timestamp = datetime.now(timezone.utc)
        session.execute(delete(LoginSession).where(LoginSession.expires_at <= timestamp))
        previous = request.cookies.get(COOKIE)
        if previous:
            session.execute(delete(LoginSession).where(LoginSession.token_hash == token_hash(previous)))
        session.add(LoginSession(token_hash=token_hash(token), account_id=account.id,
                                 expires_at=timestamp + timedelta(seconds=SESSION_SECONDS)))
        result = AccountRead.model_validate(account)
    forget_attempt(keys, now)
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https" or getenv("PULMOGUARD_SECURE_COOKIE") == "1")
    return result


@router.get("/auth/me")
def me(account: CurrentAccount) -> AccountRead:
    return account


@router.post("/auth/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    if token := request.cookies.get(COOKIE):
        with SessionFactory.begin() as session:
            session.execute(delete(LoginSession).where(LoginSession.token_hash == token_hash(token)))
    response.delete_cookie(COOKIE, httponly=True, samesite="strict")
    return {"ok": True}


@router.post("/auth/password", status_code=204)
def change_password(data: PasswordChange, request: Request, current: CurrentAccount) -> None:
    now = monotonic()
    keys = register_attempt(request.client.host if request.client else "local", current.username, now)
    with SessionFactory.begin() as session:
        account = session.get(Account, current.id)
        if not password_matches(data.current_password, account.password_hash):
            raise HTTPException(400, "Le mot de passe actuel est incorrect.")
        if data.new_password == data.current_password:
            raise HTTPException(400, "Choisis un mot de passe différent de l’actuel.")
        account.password_hash = password_record(data.new_password)
        # Keep this session and close the ones opened elsewhere.
        session.execute(delete(LoginSession).where(
            LoginSession.account_id == account.id,
            LoginSession.token_hash != token_hash(request.cookies[COOKIE]),
        ))
    forget_attempt(keys, now)


@router.get("/admin/doctors", dependencies=[Depends(require_admin)])
def doctors() -> list[DoctorRead]:
    with SessionFactory() as session:
        rows = session.execute(
            select(Account, func.count(PatientFolder.id)).outerjoin(PatientFolder, PatientFolder.owner_id == Account.id)
            .where(Account.role == "doctor").group_by(Account.id).order_by(Account.display_name, Account.id)
        )
        return [DoctorRead.model_validate(account).model_copy(update={"folder_count": count}) for account, count in rows]


@router.post("/admin/doctors", status_code=201)
def create_doctor(data: AccountCreate, admin: Annotated[AccountRead, Depends(require_admin)]) -> DoctorRead:
    doctor = store_account(data, "doctor")
    with SessionFactory.begin() as session:
        journal(session, admin.id, "doctor_created", doctor_id=doctor.id)
    return DoctorRead(**doctor.model_dump())


def require_doctor_account(session, doctor_id: UUID) -> Account:
    doctor = session.get(Account, doctor_id)
    if doctor is None or doctor.role != "doctor":
        raise HTTPException(404, "Compte médecin introuvable.")
    return doctor


@router.patch("/admin/doctors/{doctor_id}", status_code=204)
def update_doctor(doctor_id: UUID, data: DoctorUpdate, admin: Annotated[AccountRead, Depends(require_admin)]) -> None:
    with SessionFactory.begin() as session:
        doctor = require_doctor_account(session, doctor_id)
        if doctor.active == data.active:
            return
        doctor.active = data.active
        if not data.active:
            session.execute(delete(LoginSession).where(LoginSession.account_id == doctor_id))
        journal(session, admin.id, "doctor_enabled" if data.active else "doctor_disabled", doctor_id=doctor_id)


@router.post("/admin/doctors/{doctor_id}/password", status_code=204)
def reset_password(doctor_id: UUID, data: PasswordReset, admin: Annotated[AccountRead, Depends(require_admin)]) -> None:
    with SessionFactory.begin() as session:
        doctor = require_doctor_account(session, doctor_id)
        doctor.password_hash = password_record(data.password)
        session.execute(delete(LoginSession).where(LoginSession.account_id == doctor_id))
        journal(session, admin.id, "password_reset", doctor_id=doctor_id)


@router.patch("/admin/folders/{folder_id}/owner", status_code=204)
def transfer_folder(folder_id: UUID, data: FolderAssignment, admin: Annotated[AccountRead, Depends(require_admin)]) -> None:
    with SessionFactory.begin() as session:
        doctor = require_doctor_account(session, data.doctor_id)
        if not doctor.active:
            raise HTTPException(409, "Ce compte médecin est désactivé.")
        folder = session.get(PatientFolder, folder_id, with_for_update=True)
        if folder is None:
            raise HTTPException(404, "Dossier introuvable.")
        if folder.owner_id == data.doctor_id:
            raise HTTPException(409, "Ce dossier appartient déjà à ce médecin.")
        action = "folder_assigned" if folder.owner_id is None else "folder_transferred"
        folder.owner_id = data.doctor_id
        journal(session, admin.id, action, folder_id=folder_id, doctor_id=data.doctor_id)


@router.get("/admin/journal", dependencies=[Depends(require_admin)])
def read_journal(
    doctor_id: UUID | None = None, start: date | None = None, end: date | None = None,
    limit: int = Query(default=50, ge=1, le=100), offset: int = Query(default=0, ge=0),
) -> list[JournalEntry]:
    query = (select(AdminAccess, Account.display_name, PatientFolder.first_name, PatientFolder.last_name)
             .outerjoin(Account, Account.id == AdminAccess.doctor_id)
             .outerjoin(PatientFolder, PatientFolder.id == AdminAccess.folder_id))
    if doctor_id:
        query = query.where(AdminAccess.doctor_id == doctor_id)
    if start:
        query = query.where(AdminAccess.accessed_at >= datetime.combine(start, time.min, timezone.utc))
    if end:
        query = query.where(AdminAccess.accessed_at < datetime.combine(end + timedelta(days=1), time.min, timezone.utc))
    query = query.order_by(AdminAccess.accessed_at.desc(), AdminAccess.id).offset(offset).limit(limit)
    with SessionFactory() as session:
        return [JournalEntry(id=row.id, accessed_at=row.accessed_at, action=row.action, doctor=doctor,
                             folder_id=row.folder_id, patient=f"{first} {last}" if first else None)
                for row, doctor, first, last in session.execute(query)]


@router.get("/admin/unassigned-folders", dependencies=[Depends(require_admin)])
def unassigned_folders() -> list[FolderRead]:
    with SessionFactory() as session:
        folders = session.scalars(select(PatientFolder).where(PatientFolder.owner_id.is_(None))
                                  .order_by(PatientFolder.created_at.desc(), PatientFolder.id))
        return [FolderRead.model_validate(folder) for folder in folders]


def new_password() -> str:
    password = getpass("Mot de passe (12 caractères minimum) : ")
    if password != getpass("Confirme le mot de passe : "):
        raise SystemExit("Les mots de passe diffèrent.")
    return password


def create_admin() -> None:
    username = input("Identifiant admin : ")
    display_name = input("Nom affiché : ")
    try:
        store_account(AccountCreate(username=username, display_name=display_name, password=new_password()), "admin")
    except ValidationError as exc:
        raise SystemExit("Identifiant, nom ou mot de passe invalide.") from exc
    except HTTPException as exc:
        raise SystemExit(exc.detail) from exc
    print("Compte administrateur créé.")


def reset_admin() -> None:
    try:
        password = PasswordReset(password=new_password()).password
    except ValidationError as exc:
        raise SystemExit("Le mot de passe doit contenir entre 12 et 128 caractères.") from exc
    with SessionFactory.begin() as session:
        admin = session.scalar(select(Account).where(Account.role == "admin"))
        if admin is None:
            raise SystemExit("Aucun compte administrateur.")
        admin.password_hash = password_record(password)
        session.execute(delete(LoginSession).where(LoginSession.account_id == admin.id))
    print("Mot de passe administrateur modifié.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gérer le compte administrateur")
    parser.add_argument("command", nargs="?", choices=("create", "reset"), default="create")
    {"create": create_admin, "reset": reset_admin}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
