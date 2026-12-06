"""Condair Cloud (HumiLife) API client.

Token handling is built to survive for weeks without a reload:
- the access token is refreshed shortly before it expires;
- if the refresh fails for any reason (expired/rotated refresh token, HTTP
  error, odd response) the client logs in again with the stored credentials;
- a request answered with 401/403 triggers one re-login and one retry;
- all token work is serialised with a lock, so parallel entity updates never
  race each other with the same (single-use) refresh token.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

import aiohttp

_LOGGER = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://hlkc-api-management.azure-api.net"
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=30)
# Refresh this many seconds before the access token actually expires.
TOKEN_EXPIRY_MARGIN = 120


class CondairError(Exception):
    """Base error for the Condair API."""


class CondairAuthError(CondairError):
    """Credentials were rejected."""


class CondairConnectionError(CondairError):
    """The API could not be reached or answered unexpectedly."""


class CondairApi:
    """Client for the Condair Cloud API."""

    def __init__(
        self,
        session: aiohttp.ClientSession | None = None,
        base_url: str = DEFAULT_BASE_URL,
    ) -> None:
        self._session = session
        self._owns_session = session is None
        self._base_url = base_url.rstrip("/")

        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self._token_expires_at: float = 0.0

        self._username: str | None = None
        self._password: str | None = None

        self._token_lock = asyncio.Lock()

    # ---------------------------
    # Session & low-level requests
    # ---------------------------
    async def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=REQUEST_TIMEOUT)
            self._owns_session = True
        return self._session

    def _get_auth_header(self) -> dict:
        if self._access_token:
            return {"Authorization": f"Bearer {self._access_token}"}
        return {}

    async def _raw_request(
        self,
        method: str,
        endpoint: str,
        data: dict | None = None,
        auth: bool = True,
    ) -> tuple[int, dict | list]:
        """Send one request. Returns (status, parsed body); never raises on HTTP status."""
        session = await self._ensure_session()
        url = f"{self._base_url}/{endpoint.lstrip('/')}"
        headers = self._get_auth_header() if auth else {}

        if data is not None and _LOGGER.isEnabledFor(logging.DEBUG):
            safe = {k: ("***" if "password" in k or "token" in k else v) for k, v in data.items()}
            _LOGGER.debug("%s %s\n%s", method, url, json.dumps(safe, indent=2, default=str))
        else:
            _LOGGER.debug("%s %s", method, url)

        try:
            async with session.request(
                method, url, json=data, headers=headers, timeout=REQUEST_TIMEOUT
            ) as resp:
                ctype = resp.headers.get("Content-Type", "").lower()
                if "json" in ctype:
                    try:
                        body = await resp.json(content_type=None)
                    except (aiohttp.ContentTypeError, ValueError):
                        body = {}
                else:
                    text_body = await resp.text()
                    _LOGGER.debug("Non-JSON response (%s): %s", resp.status, text_body[:500])
                    body = {}
                return resp.status, body
        except (aiohttp.ClientError, asyncio.TimeoutError) as err:
            raise CondairConnectionError(f"{method} {url} failed: {err}") from err

    async def _request(
        self, method: str, endpoint: str, data: dict | None = None
    ) -> dict | list:
        """Authenticated request with automatic token refresh and one retry on 401/403."""
        await self._ensure_valid_token()
        sent_token = self._access_token
        status, body = await self._raw_request(method, endpoint, data)

        if status in (401, 403):
            _LOGGER.info(
                "Condair API answered %s for %s; logging in again and retrying.",
                status,
                endpoint,
            )
            await self._relogin(stale_token=sent_token)
            status, body = await self._raw_request(method, endpoint, data)

        if status >= 400:
            raise CondairConnectionError(f"{method} {endpoint} returned HTTP {status}: {body}")
        return body

    # ---------------------------
    # Auth
    # ---------------------------
    def _store_tokens(self, resp: dict) -> bool:
        access = resp.get("access_token")
        if not access:
            return False
        self._access_token = access
        # Some refresh responses don't rotate the refresh token: keep the old one then.
        self._refresh_token = resp.get("refresh_token") or self._refresh_token
        try:
            expires_in = int(resp.get("expires_in", 3600))
        except (TypeError, ValueError):
            expires_in = 3600
        self._token_expires_at = time.time() + max(expires_in - TOKEN_EXPIRY_MARGIN, 30)
        return True

    async def _login(self) -> None:
        """Log in with the stored credentials. Raises CondairAuthError / CondairConnectionError."""
        if not self._username or not self._password:
            raise CondairAuthError("No credentials stored")

        status, resp = await self._raw_request(
            "POST",
            "userapi/users/signin",
            {"username": self._username, "password": self._password},
            auth=False,
        )
        if status in (400, 401, 403) or (isinstance(resp, dict) and "error" in resp):
            raise CondairAuthError(f"Login rejected (HTTP {status}): {resp}")
        if status >= 400:
            raise CondairConnectionError(f"Login failed with HTTP {status}")
        if not isinstance(resp, dict) or not self._store_tokens(resp):
            raise CondairConnectionError(f"Unexpected login response: {resp}")
        _LOGGER.info("Logged in to Condair Cloud.")

    async def _refresh(self) -> bool:
        """Try the refresh token. Returns False on any failure (caller then logs in)."""
        if not self._refresh_token:
            return False
        try:
            status, resp = await self._raw_request(
                "POST",
                "userapi/users/refresh",
                {"refresh_token": self._refresh_token},
                auth=False,
            )
        except CondairConnectionError as err:
            _LOGGER.warning("Token refresh failed: %s", err)
            return False

        if status >= 400 or not isinstance(resp, dict) or "error" in resp:
            _LOGGER.info("Token refresh rejected (HTTP %s); will log in again.", status)
            return False
        if not self._store_tokens(resp):
            _LOGGER.info("Token refresh returned no access token; will log in again.")
            return False
        _LOGGER.debug("Condair token refreshed.")
        return True

    async def _ensure_valid_token(self) -> None:
        if self._access_token and time.time() < self._token_expires_at:
            return
        async with self._token_lock:
            # Another task may have refreshed while we waited for the lock.
            if self._access_token and time.time() < self._token_expires_at:
                return
            if not await self._refresh():
                await self._login()

    async def _relogin(self, stale_token: str | None) -> None:
        async with self._token_lock:
            # Skip if another task already replaced the token that got rejected.
            if self._access_token and self._access_token != stale_token:
                return
            if not await self._refresh():
                await self._login()

    async def authenticate(self, username: str, password: str) -> bool:
        """Initial login. Returns True on success, False if credentials are wrong.

        Raises CondairConnectionError if the API cannot be reached, so callers can
        retry later instead of treating a network outage as bad credentials.
        """
        self._username = username
        self._password = password
        async with self._token_lock:
            try:
                await self._login()
            except CondairAuthError as err:
                _LOGGER.error("Condair login failed: %s", err)
                return False
        return True

    # ---------------------------
    # Data fetching
    # ---------------------------
    async def get_devices(self) -> list[dict]:
        resp = await self._request("GET", "api/condair/sensor-instances?pageSize=999")
        if isinstance(resp, dict) and "data" in resp:
            return resp["data"]
        _LOGGER.warning("Unexpected get_devices response: %s", resp)
        return []

    async def get_latest_datapoints(self, unique_id: str) -> dict:
        """Parse latest datapoints into humidity_avg, temperature_avg, target_humidity, is_on."""
        raw_data = await self._request(
            "GET", f"api/condair/sensor-instances/{unique_id}/latest-datapoint-values"
        )
        if not isinstance(raw_data, list):
            raise CondairConnectionError(
                f"Expected a list from latest-datapoint-values, got: {raw_data}"
            )

        parsed: dict = {}
        for dp in raw_data:
            name = dp.get("dataPointName", "")
            val_str = dp.get("value")
            numeric_val = None
            if val_str is not None:
                try:
                    numeric_val = float(val_str)
                except (TypeError, ValueError):
                    pass

            if name == "Humidity Average" and numeric_val is not None:
                parsed["humidity_avg"] = numeric_val
            elif name == "Temperature Average" and numeric_val is not None:
                parsed["temperature_avg"] = numeric_val
            elif name == "Humidity Reference" and numeric_val is not None:
                parsed["target_humidity"] = numeric_val
            elif name == "Area OnOff":
                parsed["is_on"] = numeric_val == 1.0

        return parsed

    # ---------------------------
    # Actions
    # ---------------------------
    async def get_actions(self, unique_id: str) -> list[dict]:
        resp = await self._request("GET", f"api/condair/sensor-instances/{unique_id}/actions")
        if isinstance(resp, list):
            return resp
        _LOGGER.warning("Expected list from get_actions, got: %s", resp)
        return []

    async def invoke_action(self, action_id: str, unique_id: str, variable_value: str) -> bool:
        payload = {
            "actionId": action_id,
            "uniqueId": unique_id,
            "variables": [{"value": variable_value, "varName": "$value$"}],
        }
        try:
            resp = await self._request("POST", "api/condair/invoke-action", payload)
        except CondairError as err:
            _LOGGER.error("invoke_action failed: %s", err)
            return False
        if isinstance(resp, dict) and "error" in resp:
            _LOGGER.error("invoke_action returned error: %s", resp)
            return False
        return True

    async def set_on_off(self, unique_id: str, turn_on: bool) -> bool:
        actions = await self.get_actions(unique_id)
        onoff_action = next((a for a in actions if a.get("name") == "Area OnOff"), None)
        if not onoff_action:
            _LOGGER.error("No 'Area OnOff' action found for %s", unique_id)
            return False
        return await self.invoke_action(onoff_action["id"], unique_id, "1" if turn_on else "0")

    async def set_humidity_reference(self, unique_id: str, humidity: int) -> bool:
        actions = await self.get_actions(unique_id)
        hr_action = next((a for a in actions if a.get("name") == "Humidity Reference"), None)
        if not hr_action:
            _LOGGER.error("No 'Humidity Reference' action for %s", unique_id)
            return False
        return await self.invoke_action(hr_action["id"], unique_id, str(humidity))

    async def close_session(self) -> None:
        if self._owns_session and self._session and not self._session.closed:
            await self._session.close()
            _LOGGER.debug("Closed aiohttp session.")
        self._session = None
