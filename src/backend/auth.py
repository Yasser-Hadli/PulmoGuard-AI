"""Accounts and same-origin sessions for the local workspace."""

from datetime import datetime, timedelta, timezone
from getpass import getpass
from hashlib import scrypt, sha256
from hmac import compare_digest
from os import getenv
from secrets import token_bytes, token_urlsafe
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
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
LOGIN_LIMIT = 12
_login_attempts: dict[str, list[float]] = {}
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
    folder_count: int


class FolderAssignment(BaseModel):
    doctor_id: UUID


def password_digest(password: str, salt: bytes) -> str:
    with _password_slots:
        digest = scrypt(password.encode(), salt=salt, n=2**17, r=8, p=1, dklen=32, maxmem=192 * 1024**2)
    return digest.hex()


def store_account(data: AccountCreate, role: Literal["admin", "doctor"]) -> AccountRead:
    salt = token_bytes(16)
    password_hash = salt.hex() + ":" + password_digest(data.password, salt)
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
                .where(LoginSession.token_hash == token_hash(token), LoginSession.expires_at > datetime.now(timezone.utc))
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


def folder_access(folder_id: UUID, account: CurrentAccount, request: Request) -> AccountRead:
    if account.role == "admin" and request.method != "GET":
        raise HTTPException(403, "L’administrateur consulte les dossiers en lecture seule.")
    with SessionFactory() as session:
        query = select(PatientFolder.id).where(PatientFolder.id == folder_id)
        if account.role == "doctor":
            query = query.where(PatientFolder.owner_id == account.id)
        if session.scalar(query) is None:
            raise HTTPException(404, "Dossier introuvable")
    return account


@router.post("/auth/login")
def login(data: Login, request: Request, response: Response) -> AccountRead:
    address = request.client.host if request.client else "local"
    now = monotonic()
    with _login_lock:
        attempts = [t for t in _login_attempts.get(address, []) if now - t < LOGIN_WINDOW]
        if len(attempts) >= LOGIN_LIMIT:
            raise HTTPException(429, "Trop de tentatives. Réessaie dans une minute.")
        # Reserve each attempt before running the password check.
        _login_attempts[address] = [*attempts, now]

    with SessionFactory.begin() as session:
        account = session.scalar(select(Account).where(Account.username == data.username))
        salt, expected = account.password_hash.split(":") if account else ("0" * 32, "0" * 64)
        if not compare_digest(password_digest(data.password, bytes.fromhex(salt)), expected) or account is None:
            raise HTTPException(401, "Identifiant ou mot de passe incorrect.")
        token = token_urlsafe(32)
        timestamp = datetime.now(timezone.utc)
        session.execute(delete(LoginSession).where(LoginSession.expires_at <= timestamp))
        previous = request.cookies.get(COOKIE)
        if previous:
            session.execute(delete(LoginSession).where(LoginSession.token_hash == token_hash(previous)))
        session.add(LoginSession(token_hash=token_hash(token), account_id=account.id,
                                 expires_at=timestamp + timedelta(seconds=SESSION_SECONDS)))
        result = AccountRead.model_validate(account)
    with _login_lock:
        _login_attempts[address] = [t for t in _login_attempts.get(address, []) if t != now]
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


@router.get("/admin/doctors", dependencies=[Depends(require_admin)])
def doctors() -> list[DoctorRead]:
    with SessionFactory() as session:
        rows = session.execute(
            select(Account, func.count(PatientFolder.id)).outerjoin(PatientFolder, PatientFolder.owner_id == Account.id)
            .where(Account.role == "doctor").group_by(Account.id).order_by(Account.display_name, Account.id)
        )
        return [DoctorRead(**AccountRead.model_validate(account).model_dump(), folder_count=count)
                for account, count in rows]


@router.post("/admin/doctors", status_code=201, dependencies=[Depends(require_admin)])
def create_doctor(data: AccountCreate) -> AccountRead:
    return store_account(data, "doctor")


@router.get("/admin/unassigned-folders", dependencies=[Depends(require_admin)])
def unassigned_folders() -> list[FolderRead]:
    with SessionFactory() as session:
        folders = session.scalars(select(PatientFolder).where(PatientFolder.owner_id.is_(None))
                                  .order_by(PatientFolder.created_at.desc(), PatientFolder.id))
        return [FolderRead.model_validate(folder) for folder in folders]


@router.patch("/admin/unassigned-folders/{folder_id}", status_code=204)
def assign_folder(folder_id: UUID, data: FolderAssignment,
                  account: Annotated[AccountRead, Depends(require_admin)]) -> None:
    with SessionFactory.begin() as session:
        if session.scalar(select(Account.id).where(Account.id == data.doctor_id, Account.role == "doctor")) is None:
            raise HTTPException(404, "Compte médecin introuvable.")
        folder = session.get(PatientFolder, folder_id, with_for_update=True)
        if folder is None:
            raise HTTPException(404, "Dossier introuvable.")
        if folder.owner_id is not None:
            raise HTTPException(409, "Ce dossier est déjà attribué.")
        folder.owner_id = data.doctor_id
        session.add(AdminAccess(admin_id=account.id, folder_id=folder_id))


def main() -> None:
    username = input("Identifiant admin : ")
    display_name = input("Nom affiché : ")
    password = getpass("Mot de passe (12 caractères minimum) : ")
    if password != getpass("Confirme le mot de passe : "):
        raise SystemExit("Les mots de passe diffèrent.")
    try:
        store_account(AccountCreate(username=username, display_name=display_name, password=password), "admin")
    except ValidationError as exc:
        raise SystemExit("Identifiant, nom ou mot de passe invalide.") from exc
    except HTTPException as exc:
        raise SystemExit(exc.detail) from exc
    print("Compte administrateur créé.")


if __name__ == "__main__":
    main()
