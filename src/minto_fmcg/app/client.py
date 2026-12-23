"""Dashboard client: bounded requests and consistent published-snapshot reads."""

import requests


class ServiceError(RuntimeError):
    """A useful user-facing API error without credentials or stack traces."""


class OperationsClient:
    def __init__(self, base_url, api_key=""):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def request(self, method, path, *, params=None, body=None):
        try:
            response = requests.request(
                method,
                self.base_url + path,
                headers=self.headers,
                params=params,
                json=body,
                timeout=(5, 60),
            )
        except requests.RequestException as exc:
            raise ServiceError(
                "The operations service is unavailable. Check that the API is running, then refresh."
            ) from exc
        if not response.ok:
            try:
                detail = response.json().get("detail", "Request could not be completed")
            except ValueError:
                detail = "Request could not be completed"
            raise ServiceError(f"Service response {response.status_code}: {detail}")
        return response.json()

    def get(self, path, **params):
        return self.request("GET", path, params=params)

    def post(self, path, body):
        return self.request("POST", path, body=body)

    def upload(self, filename, content, sheet="0"):
        try:
            response = requests.post(
                self.base_url + "/v1/data/uploads",
                headers=self.headers,
                files={"file": (filename, content)},
                data={"sheet": str(sheet)},
                timeout=(5, 120),
            )
        except requests.RequestException as exc:
            raise ServiceError(
                "Upload could not reach the service; your existing data remain available."
            ) from exc
        if not response.ok:
            try:
                detail = response.json().get("detail", "Upload was rejected")
            except ValueError:
                detail = "Upload was rejected"
            raise ServiceError(str(detail))
        return response.json()

    @staticmethod
    def check_snapshot(payload, run_key):
        if payload.get("metadata", {}).get("run_key") != run_key:
            raise ServiceError(
                "A newer daily snapshot is available. Refresh the workspace to keep all views on the same version."
            )
        return payload

    def table(self, path, run_key, **params):
        records = []
        for offset in range(0, 100000, 1000):
            payload = self.check_snapshot(
                self.get(path, offset=offset, limit=1000, **params), run_key
            )
            page = payload["records"]
            records.extend(page)
            if len(records) >= payload["total"]:
                return records
            if not page:
                raise ServiceError(
                    "The service returned an incomplete table; refresh before using it."
                )
        raise ServiceError(
            "This view exceeds the interactive row limit. Narrow the product or store selection."
        )
