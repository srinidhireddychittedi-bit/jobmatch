# Authentication (Phase 6)

Code: `src/jobmatch/api/auth.py`. Tests: `tests/test_auth.py`.
Follows https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/

- `POST /auth/signup` (`email`, `password` 8-128 chars) and `POST /auth/login`
  (OAuth2 form: `username` is the email) both return `{"access_token": ...}`.
- Passwords are stored only as **Argon2id** hashes (pwdlib).
- The token is a **JWT** (PyJWT, HS256) with `sub` (user id), `iat`, `exp`
  (12 hours by default, `JOBMATCH_TOKEN_TTL_MINUTES`). The client sends
  `Authorization: Bearer <token>`.
- Every route except search, health and the auth routes takes the user from
  the token (`CurrentUserId`), never from the URL or body. So one user can't
  read or change another's data; tests cover this for memories and
  conversations.
- Wrong password and unknown email give the same answer, and a dummy hash is
  checked for unknown emails so the response time doesn't reveal which
  emails exist. (Sign-up does say "email already exists": a normal trade-off.)
- The decoder fixes the allowed algorithm, so a token with `alg: none` or
  a different secret is rejected (tested).
- `JOBMATCH_JWT_SECRET` must be set in production (`openssl rand -hex 32`);
  without it, token creation raises. Local and test use a fixed dev value.
- CORS: only `JOBMATCH_CORS_ORIGINS` (default `http://localhost:3000`) may
  call the API from a browser.

## Known limits (not done yet)

- No rate limiting on login (planned with Phase 8 hardening), so a password
  can be guessed at the speed Argon2 allows.
- No logout or token revocation: a token is valid until it expires.
- No password reset or email verification (needs an email service: an
  account decision for Phase 8).
- The web UI will keep the token in memory/`sessionStorage`, which JavaScript
  can read, so a cross-site-scripting bug would expose it. httpOnly cookies
  would be stronger; they need CSRF protection and are a later hardening step.
