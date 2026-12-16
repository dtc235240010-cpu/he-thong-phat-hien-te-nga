from __future__ import annotations

import asyncio
import inspect
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import urllib.error
import urllib.request
import uuid

try:
    from zalo_bot import Bot, Update
    ZALO_SDK_AVAILABLE = True
except ImportError:
    Bot = None  # type: ignore
    Update = None  # type: ignore
    ZALO_SDK_AVAILABLE = False


class ZaloAlertService:
    """Quản lý Zalo Bot (Polling get_update) và gửi trực tiếp cảnh báo té ngã kèm ảnh JPEG."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self.token = os.environ.get("FALLGUARD_ZALO_BOT_TOKEN", "").strip()
        self.secret_token = os.environ.get("FALLGUARD_ZALO_SECRET_TOKEN", "").strip()
        self.public_url = os.environ.get("FALLGUARD_PUBLIC_URL", "").strip().rstrip("/")
        self.api_base = f"https://bot-api.zaloplatforms.com/bot{self.token}" if self.token else ""
        self.subscribers_file = root_dir / "zalo_subscribers.json"
        self._lock = threading.Lock()
        self._subscribers: set[str] = self._load_subscribers()

        self.bot: Any = None
        self.webhook_registered = False
        self._polling_started = False

        if ZALO_SDK_AVAILABLE and self.token:
            self.bot = Bot(token=self.token)
            self._start_polling()

    def _load_subscribers(self) -> set[str]:
        ids: set[str] = set()
        env_ids = os.environ.get("FALLGUARD_ZALO_CHAT_IDS", "").strip()
        if env_ids:
            for item in env_ids.split(","):
                clean = item.strip()
                if clean:
                    ids.add(clean)

        if self.subscribers_file.exists():
            try:
                data = json.loads(self.subscribers_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    ids.update(str(x).strip() for x in data if str(x).strip())
            except Exception:
                pass
        return ids

    def _save_subscribers(self) -> None:
        try:
            self.subscribers_file.write_text(
                json.dumps(sorted(self._subscribers), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[ZALO BOT ERROR] Không lưu được danh sách chat_id: {exc}", flush=True)

    def add_subscriber(self, chat_id: str) -> bool:
        clean = str(chat_id).strip()
        if not clean:
            return False
        with self._lock:
            is_new = clean not in self._subscribers
            self._subscribers.add(clean)
            self._save_subscribers()
        return is_new

    def remove_subscriber(self, chat_id: str) -> bool:
        clean = str(chat_id).strip()
        with self._lock:
            existed = clean in self._subscribers
            self._subscribers.discard(clean)
            self._save_subscribers()
        return existed

    def get_subscribers(self) -> list[str]:
        with self._lock:
            return list(self._subscribers)

    def _post_zalo_json(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Gọi Zalo Bot REST API bằng JSON (sendMessage)."""
        url = f"{self.api_base}/{method}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {"ok": False, "error": "Empty response"}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            return {"ok": False, "status": exc.code, "error": err_body}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _post_zalo_photo_multipart(
        self, chat_id: str, caption: str, image_bytes: bytes
    ) -> dict[str, Any]:
        """Đẩy trực tiếp file ảnh JPEG qua multipart/form-data tới endpoint sendPhoto của Zalo."""
        url = f"{self.api_base}/sendPhoto"
        boundary = f"----FallGuardBoundary{uuid.uuid4().hex}"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="chat_id"\r\n\r\n{chat_id}\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="caption"\r\n\r\n{caption}\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="photo"; filename="fall_snapshot.jpg"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8") + image_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {"ok": False, "error": "Empty response"}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            return {"ok": False, "status": exc.code, "error": err_body}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _call_bot(self, method_name: str, **kwargs: Any) -> Any:
        fn = getattr(self.bot, method_name)
        res = fn(**kwargs)
        if inspect.isawaitable(res):
            return asyncio.run(res)
        return res

    def _extract_info(self, upd: Any) -> tuple[str, str, str]:
        if isinstance(upd, dict):
            msg = upd.get("message") or {}
            chat = msg.get("chat") or upd.get("chat") or {}
            sender = msg.get("from") or upd.get("from") or {}
            chat_id = str(chat.get("id") or msg.get("chat_id") or sender.get("id") or "").strip()
            name = str(sender.get("first_name") or sender.get("display_name") or "bạn").strip()
            text = str(msg.get("text") or upd.get("text") or "").strip()
            return chat_id, name, text

        chat = getattr(upd, "effective_chat", None)
        msg = getattr(upd, "message", None)
        user = getattr(upd, "effective_user", None) or getattr(msg, "from_user", None)

        chat_id = ""
        if chat and getattr(chat, "id", None) is not None:
            chat_id = str(chat.id)
        elif msg and getattr(msg, "chat_id", None) is not None:
            chat_id = str(msg.chat_id)
        elif user and getattr(user, "id", None) is not None:
            chat_id = str(user.id)

        name = getattr(user, "first_name", "") or getattr(user, "display_name", "") or "bạn"
        text = (getattr(msg, "text", "") or "").strip()
        return chat_id.strip(), str(name).strip(), text

    def _handle_update(self, upd: Any) -> None:
        chat_id, first_name, text = self._extract_info(upd)
        if not chat_id:
            return

        cmd = text.lower().split()[0] if text else ""
        if cmd in ("/huy", "/stop"):
            self.remove_subscriber(chat_id)
            reply = "🔕 Đã hủy đăng ký nhận cảnh báo. Gõ /start bất cứ lúc nào để bật lại."
        elif cmd in ("/trangthai", "/status"):
            active = chat_id in self.get_subscribers()
            state_txt = "ĐANG BẬT nhận cảnh báo" if active else "CHƯA ĐĂNG KÝ (gõ /start để bật)"
            reply = (
                f"📡 Trạng thái FallGuard AI: Trực tuyến 24/7\n"
                f"🔔 Tài khoản của bạn: {state_txt}"
            )
        else:
            is_new = self.add_subscriber(chat_id)
            if is_new or cmd in ("/start", "/dangky"):
                print(f"[ZALO BOT] Đã đăng ký người nhận: {chat_id} ({first_name})", flush=True)
            reply = (
                f"Xin chào {first_name}!\n"
                f"✅ Bạn đã đăng ký nhận cảnh báo té ngã tự động từ FallGuard AI.\n"
                f"• Mã Chat ID của bạn: {chat_id}\n"
                f"• Gõ /trangthai để kiểm tra kết nối.\n"
                f"• Gõ /huy để ngừng nhận thông báo."
            )

        res = self._post_zalo_json("sendMessage", {"chat_id": chat_id, "text": reply})
        if not res.get("ok"):
            print(f"[ZALO BOT ERROR] Phản hồi {chat_id} thất bại: {res}", flush=True)

    def _start_polling(self) -> None:
        if self._polling_started or not self.bot:
            return
        self._polling_started = True
        threading.Thread(target=self._poll_worker, daemon=True).start()

    def _poll_worker(self) -> None:
        try:
            self._call_bot("delete_webhook")
            print("[ZALO BOT] Đã kích hoạt chế độ Polling (get_update).", flush=True)
        except Exception as exc:
            print(f"[ZALO BOT WARN] Xóa webhook cũ: {exc}", flush=True)

        sig = inspect.signature(self.bot.get_update)
        supports_timeout = "timeout" in sig.parameters
        supports_offset = "offset" in sig.parameters
        offset: int | None = None

        while True:
            try:
                kwargs: dict[str, Any] = {}
                if supports_timeout:
                    kwargs["timeout"] = 10
                if supports_offset and offset is not None:
                    kwargs["offset"] = offset

                res = self._call_bot("get_update", **kwargs)
                items = res if isinstance(res, list) else ([res] if res else [])
                for upd in items:
                    upd_id = upd.get("update_id") if isinstance(upd, dict) else getattr(upd, "update_id", None)
                    if upd_id is not None:
                        offset = int(upd_id) + 1
                    self._handle_update(upd)
            except Exception as exc:
                err_msg = str(exc)
                if "timeout" not in err_msg.lower() and "timed out" not in err_msg.lower():
                    print(f"[ZALO POLLING ERROR] {exc}", flush=True)
                time.sleep(1.5)

    def setup_webhook(self) -> tuple[bool, str]:
        if not self.token:
            return False, "Thiếu FALLGUARD_ZALO_BOT_TOKEN trong .env"
        self.webhook_registered = True
        return True, "Polling active (get_update)"

    def process_webhook_payload(self, payload: dict[str, Any]) -> None:
        if not self.bot or not payload:
            return
        try:
            upd = Update.de_json(payload, self.bot) if Update else payload
            threading.Thread(target=self._handle_update, args=(upd,), daemon=True).start()
        except Exception as exc:
            print(f"[ZALO WEBHOOK WARN] {exc}", flush=True)

    def _send_worker(
        self,
        timestamp_str: str,
        probability: float,
        source_label: str,
        image_bytes: bytes | None,
        is_test: bool,
    ) -> None:
        recipients = self.get_subscribers()
        if not self.token or not recipients:
            return

        header = "🧪 [KIỂM TRA KẾT NỐI]" if is_test else "🚨 [KHẨN CẤP] PHÁT HIỆN TÉ NGÃ!"
        caption = (
            f"{header}\n"
            f"• Thời gian: {timestamp_str}\n"
            f"• Độ tin cậy AI: {probability:.1f}%\n"
            f"• Nguồn camera: {source_label}\n"
            f"Vui lòng kiểm tra tình trạng người được giám sát ngay!"
        )

        for chat_id in recipients:
            if image_bytes:
                res = self._post_zalo_photo_multipart(
                    chat_id=chat_id,
                    caption=caption,
                    image_bytes=image_bytes,
                )
                print(f"[ZALO SEND_PHOTO] chat_id={chat_id} | bytes={len(image_bytes)} | res={res}", flush=True)
                if res.get("ok"):
                    continue

            msg_res = self._post_zalo_json(
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": caption,
                },
            )
            print(f"[ZALO SEND_MESSAGE] chat_id={chat_id} | res={msg_res}", flush=True)

    def send_fall_alert_async(
        self,
        timestamp_str: str,
        probability: float,
        source_label: str,
        image_bytes: bytes | None = None,
        is_test: bool = False,
    ) -> None:
        if not self.token or not self.get_subscribers():
            return
        threading.Thread(
            target=self._send_worker,
            args=(timestamp_str, probability, source_label, image_bytes, is_test),
            daemon=True,
        ).start()
