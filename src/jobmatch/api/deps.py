"""Reusable FastAPI dependencies.

`Annotated[Type, Depends(...)]` is FastAPI's recommended style:
https://fastapi.tiangolo.com/tutorial/dependencies/#share-annotated-dependencies
An endpoint just declares `db: DbSession` and FastAPI opens a session for the
request and closes it afterwards. Tests swap it with app.dependency_overrides.
"""

from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from jobmatch.db.session import get_session

DbSession = Annotated[Session, Depends(get_session)]
