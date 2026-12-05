"""Job source connectors and the registry of enabled ones."""

from jobmatch.ingest.connectors.arbeitnow import ArbeitnowConnector
from jobmatch.ingest.connectors.base import Connector, FetchResult, RawJob
from jobmatch.ingest.connectors.jobicy import JobicyConnector
from jobmatch.ingest.connectors.remotive import RemotiveConnector

__all__ = ["Connector", "FetchResult", "RawJob", "all_connectors"]


def all_connectors() -> list[Connector]:
    return [RemotiveConnector(), ArbeitnowConnector(), JobicyConnector()]
