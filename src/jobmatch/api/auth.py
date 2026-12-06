"""Sign-up, login and "who is this request from?".

Passwords are stored only as Argon2 hashes (pwdlib). Login returns a signed
JWT (PyJWT, HS256) that the client sends as `Authorization: Bearer <token>`.
Docs followed: https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/

Every other route gets the user from `CurrentUserId`, which reads the
token's `sub` claim; the user id is never taken from the URL or body.
"""

from datetime import UTC, datetime, timedelta
from typing import Annotated

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jwt.exceptions import InvalidTokenError
from pwdlib import PasswordHash
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from jobmatch.api.deps import DbSession
from jobmatch.config import get_settings
from jobmatch.db.models import User

router = APIRouter(prefix="/auth", tags=["auth"])

ALGORITHM = "HS256"
DEV_SECRET = "dev-only-secret-not-for-production-0123456789"  # noqa: S105
password_hash = PasswordHash.recommended()  # Argon2id
# Verified against when the email is unknown, so "no such user" and "wrong
# password" take the same time (no account enumeration by timing).
_DUMMY_HASH = password_hash.hash("not-a-real-password")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


class Credentials(BaseModel):
    email: EmailStr
    # 8+ characters; max stops someone sending megabytes to the hasher.
    password: str = Field(min_length=8, max_length=128)


class UserOut(BaseModel):
    id: int
    email: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


def _secret() -> str:
    settings = get_settings()
    secret = settings.jwt_secret.get_secret_value()
    if secret:
        return secret
    if settings.environment == "production":
        raise RuntimeError("JOBMATCH_JWT_SECRET must be set in production.")
    return DEV_SECRET


def create_token(user_id: int, now: datetime | None = None) -> str:
    issued = now or datetime.now(UTC)
    ttl = timedelta(minutes=get_settings().token_ttl_minutes)
    claims = {"sub": str(user_id), "iat": issued, "exp": issued + ttl}
    return jwt.encode(claims, _secret(), algorithm=ALGORITHM)


def _unauthorized() -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED,
        "Could not validate credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def current_user_id(db: DbSession, token: Annotated[str, Depends(oauth2_scheme)]) -> int:
    """The signed-in user's id, from a valid, unexpired token of a user that still exists."""
    try:
        # `algorithms` is explicit on purpose: never let the token choose its own.
        payload = jwt.decode(token, _secret(), algorithms=[ALGORITHM])
        user_id = int(payload["sub"])
    except (InvalidTokenError, KeyError, ValueError):
        raise _unauthorized() from None
    if db.get(User, user_id) is None:
        raise _unauthorized()
    return user_id


CurrentUserId = Annotated[int, Depends(current_user_id)]


@router.post("/signup", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
def signup(body: Credentials, db: DbSession) -> TokenOut:
    """Create an account and sign in. (Tells the caller if the email is taken.)"""
    if db.scalar(select(User.id).where(func.lower(User.email) == body.email.lower())):
        raise HTTPException(status.HTTP_409_CONFLICT, "A user with this email already exists.")
    user = User(email=body.email, password_hash=password_hash.hash(body.password))
    db.add(user)
    try:
        db.commit()
    except IntegrityError:  # two sign-ups racing: the unique index decides
        db.rollback()
        raise HTTPException(
            status.HTTP_409_CONFLICT, "A user with this email already exists."
        ) from None
    return TokenOut(access_token=create_token(user.id))


@router.post("/login", response_model=TokenOut)
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DbSession) -> TokenOut:
    """OAuth2 password flow: form fields `username` (the email) and `password`."""
    user = db.scalar(select(User).where(func.lower(User.email) == form.username.lower()))
    stored = user.password_hash if user is not None else None
    ok = password_hash.verify(form.password, stored or _DUMMY_HASH)
    if user is None or stored is None or not ok:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return TokenOut(access_token=create_token(user.id))


@router.get("/me", response_model=UserOut)
def me(user_id: CurrentUserId, db: DbSession) -> UserOut:
    user = db.get(User, user_id)
    assert user is not None  # current_user_id just checked
    return UserOut(id=user.id, email=user.email)
